"""Draw the background textures of the web console into web/assets/.

Run from the project folder, after scripts/prepare_dataset.py, with:
    .venv/bin/python scripts/make_web_textures.py

It writes:
    paper.jpg          aged paper, behind the model card and the gallery entry
    linen.jpg          a linen canvas in a gilt frame, where a photo is dropped
    bg_rest.jpg        the background of each screen: a warm haze with blurred
    bg_analysis.jpg    cards on a circle around the centre, each card a
    bg_result.jpg      painting of the dataset

Every random choice has a fixed seed, so each run draws the same pictures.
Colours are written as RGB and turned into OpenCV's BGR order by bgr().
"""

import sys
from pathlib import Path

import cv2
import numpy as np

# The script is started as a file, so Python only searches scripts/ for
# imports. Adding the project folder lets it import the brushprint package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brushprint.config import DATASET_DIR, PROJECT_DIR  # noqa: E402

ASSETS_DIR = PROJECT_DIR / "web" / "assets"

PAPER_SIDE = 1000
LINEN_SIZE = (600, 760)      # width, height
SCREEN_SIZE = (1440, 900)
CARD_SIZE = (150, 190)

PAPER_SEED = 7
LINEN_SEED = 7
CARDS_SEED = 1889

# Colours of the lights in the backgrounds.
AMBER = (226, 150, 60)
ORANGE = (200, 110, 40)
CREAM = (214, 190, 150)
RED = (150, 40, 25)

# Each light: centre x, centre y, radius x, radius y, colour, strength.
# Each ring of cards: centre, radii, number of cards, first and last angle in
# degrees, card width, the angle that is in focus, opacity, seed, side.
SCREENS = {
    "bg_rest": {
        "lights": [
            (420, 440, 260, 200, AMBER, 0.35), (180, 720, 160, 120, CREAM, 0.25),
            (1110, 300, 140, 140, ORANGE, 0.3), (1260, 520, 80, 80, RED, 0.45),
            (820, 780, 200, 110, AMBER, 0.22),
        ],
        "rings": [
            {"centre": (720, 430), "radii": (300, 330), "count": 8, "angles": (-76, 76),
             "width": 96, "focus": 0, "opacity": 0.28, "seed": 4, "side": "left"},
            {"centre": (880, 440), "radii": (560, 500), "count": 11, "angles": (-82, 82),
             "width": 170, "focus": 6, "opacity": 0.62, "seed": 3, "side": "left"},
        ],
    },
    "bg_analysis": {
        "lights": [
            (400, 330, 320, 220, AMBER, 0.26), (1180, 300, 200, 180, ORANGE, 0.22),
            (960, 720, 160, 100, RED, 0.35), (160, 760, 180, 120, CREAM, 0.2),
        ],
        "rings": [
            {"centre": (1000, 450), "radii": (520, 520), "count": 13, "angles": (-84, 84),
             "width": 120, "focus": 99, "opacity": 0.3, "seed": 5, "side": "right"},
        ],
    },
    "bg_result": {
        "lights": [
            (660, 420, 240, 170, AMBER, 0.3), (180, 300, 160, 200, CREAM, 0.2),
            (1240, 760, 140, 120, ORANGE, 0.3), (300, 820, 90, 70, RED, 0.4),
        ],
        "rings": [
            {"centre": (760, 450), "radii": (640, 520), "count": 16, "angles": (-84, 84),
             "width": 120, "focus": 99, "opacity": 0.3, "seed": 6, "side": "left"},
        ],
    },
}


# =============================================================================
# HELPERS
# =============================================================================


def bgr(red, green, blue):
    """A colour in OpenCV's channel order."""
    return np.array([blue, green, red], np.float32)


def save(name, image, quality):
    """Write a float image (0-255, BGR) as a JPEG."""
    path = ASSETS_DIR / name
    pixels = np.clip(image, 0, 255).astype(np.uint8)
    if not cv2.imwrite(str(path), pixels, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise OSError(f"could not write {path}")
    print(f"{path.stat().st_size / 1000:6.0f} KB  {name}")


def pixel_grid(width, height):
    """The x and the y coordinate of every pixel, as two images."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    return x, y


def bell(x, y, centre, spread):
    """An image that is 1 at centre and falls to 0 around it (a Gaussian)."""
    return np.exp(-(((x - centre[0]) / spread[0]) ** 2 + ((y - centre[1]) / spread[1]) ** 2))


def cloud_noise(width, height, octaves, cells, seed):
    """Cloudy noise from 0 to 1: random grids of finer and finer cells, added up."""
    rng = np.random.default_rng(seed)
    total = np.zeros((height, width), np.float32)
    weight = 1.0
    for octave in range(octaves):
        size = cells * 2 ** octave
        rows = max(2, height * size // max(height, width))
        columns = max(2, width * size // max(height, width))
        grid = rng.random((rows, columns)).astype(np.float32)
        total += weight * cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)
        weight *= 0.55  # finer cells count less
    return (total - total.min()) / (total.max() - total.min())


# =============================================================================
# PAPER AND LINEN
# =============================================================================


def paper_fibres(rng):
    """1,400 short thin lines in random directions."""
    fibres = np.zeros((PAPER_SIDE, PAPER_SIDE), np.float32)
    for _ in range(1400):
        x, y = rng.integers(0, PAPER_SIDE), rng.integers(0, PAPER_SIDE)
        angle = rng.uniform(0, np.pi)
        length = rng.integers(6, 30)
        end = (int(x + length * np.cos(angle)), int(y + length * np.sin(angle)))
        cv2.line(fibres, (int(x), int(y)), end, float(rng.uniform(0.2, 1)), 1, cv2.LINE_AA)
    return cv2.GaussianBlur(fibres, (0, 0), 0.6)


def paper_stain(rng):
    """One soft round stain with a darker rim."""
    x, y = rng.integers(0, PAPER_SIDE), rng.integers(0, PAPER_SIDE)
    radius = rng.integers(40, 160)
    stain = np.zeros((PAPER_SIDE, PAPER_SIDE), np.float32)
    cv2.circle(stain, (int(x), int(y)), int(radius), 1, -1, cv2.LINE_AA)
    clouds = cloud_noise(PAPER_SIDE, PAPER_SIDE, 4, 6, int(rng.integers(99)))
    stain = cv2.GaussianBlur(stain, (0, 0), radius / 3) * clouds
    # The Laplacian is negative where the stain bends downwards, at its rim.
    rim = np.clip(cv2.Laplacian(cv2.GaussianBlur(stain, (0, 0), 4), cv2.CV_32F) * -40, 0, 1)
    return stain * 34 + rim * 26


def draw_paper():
    """Aged paper: clouds of two browns, fibres, stains, specks, grain and burnt edges."""
    rng = np.random.default_rng(PAPER_SEED)
    dark, light = bgr(180, 138, 82), bgr(236, 212, 162)
    clouds = cloud_noise(PAPER_SIDE, PAPER_SIDE, 7, 3, 1)
    paper = dark + (light - dark) * (0.35 + 0.65 * clouds[..., None])

    paper -= paper_fibres(rng)[..., None] * 14
    for _ in range(9):
        # A stain takes away more blue than red, so it looks brown.
        paper -= paper_stain(rng)[..., None] * bgr(0.9, 1.25, 1.7)
    specks = (rng.random((PAPER_SIDE, PAPER_SIDE)) > 0.9985).astype(np.float32)
    paper -= cv2.GaussianBlur(specks, (0, 0), 0.8)[..., None] * 160
    paper += rng.normal(0, 5, (PAPER_SIDE, PAPER_SIDE))[..., None]

    x, y = pixel_grid(PAPER_SIDE, PAPER_SIDE)
    from_centre_x = (x - PAPER_SIDE / 2) / (PAPER_SIDE * 0.56)
    from_centre_y = (y - PAPER_SIDE / 2) / (PAPER_SIDE * 0.56)
    burnt_edges = np.clip(1 - 0.38 * (from_centre_x ** 6 + from_centre_y ** 6), 0.55, 1)
    lamp = bell(x, y, (PAPER_SIDE * 0.3, PAPER_SIDE * 0.25), (PAPER_SIDE * 0.6, PAPER_SIDE * 0.6))
    return paper * (burnt_edges * (0.92 + 0.12 * lamp))[..., None]


def draw_frame(linen):
    """A gilt double frame with a small diamond in each corner, drawn into linen."""
    width, height = LINEN_SIZE
    gold, dark = (64, 150, 214), (24, 48, 86)  # BGR
    for margin, colour, thickness in [(26, dark, 2), (27, gold, 1), (40, dark, 1)]:
        corner = (width - 1 - margin, height - 1 - margin)
        cv2.rectangle(linen, (margin, margin), corner, colour, thickness, cv2.LINE_AA)
    for x in (40, width - 41):
        for y in (40, height - 41):
            diamond = np.array([[x, y - 12], [x + 12, y], [x, y + 12], [x - 12, y]], np.int32)
            cv2.polylines(linen, [diamond], True, dark, 2, cv2.LINE_AA)
            cv2.circle(linen, (x, y), 3, dark, -1, cv2.LINE_AA)


def draw_linen():
    """Woven linen lit from the front, with a frame."""
    rng = np.random.default_rng(LINEN_SEED)
    width, height = LINEN_SIZE
    x, y = pixel_grid(width, height)
    # Threads in both directions; the horizontal ones are slightly wavy.
    upright = np.sin(x * 1.9) * 0.5 + 0.5
    across = np.sin(y * 1.9 + np.sin(x * 0.07) * 2) * 0.5 + 0.5
    weave = cv2.GaussianBlur((upright + across) / 2, (0, 0), 0.7)
    tone = (0.55 * weave + 0.25 * cloud_noise(width, height, 6, 8, 3)
            + 0.2 * cloud_noise(width, height, 5, 2, 4))

    dark, light = bgr(110, 71, 28), bgr(246, 218, 156)
    linen = dark + (light - dark) * (0.45 + 0.5 * tone[..., None])
    lamp = bell(x, y, (width * 0.5, height * 0.42), (width * 0.55, height * 0.55))
    linen *= (0.62 + 0.5 * lamp)[..., None]
    linen += rng.normal(0, 4, (height, width))[..., None]
    # OpenCV draws on 32-bit floats, not on 64-bit ones.
    linen = linen.astype(np.float32)
    draw_frame(linen)
    # The last 18 pixels get darker, as if the canvas had a thickness.
    to_edge = np.minimum.reduce([x, y, width - 1 - x, height - 1 - y])
    return linen * (0.55 + 0.45 * np.clip(to_edge / 18, 0, 1))[..., None]


# =============================================================================
# BACKGROUNDS
# =============================================================================


def draw_haze(lights):
    """A dark room with a pale glow at the top, blurred lights and dark corners."""
    width, height = SCREEN_SIZE
    x, y = pixel_grid(width, height)
    haze = np.zeros((height, width, 3), np.float32) + bgr(20, 15, 12)
    haze += bell(x, y, (760, -160), (1000, 560))[..., None] * bgr(84, 70, 58)
    haze += np.exp(-(((y - 1000) / 380) ** 2))[..., None] * bgr(24, 16, 10)

    # Drawn at a quarter of the size: the blur is wide, so nothing is lost.
    small = np.zeros((height // 4, width // 4, 3), np.float32)
    for centre_x, centre_y, radius_x, radius_y, colour, strength in lights:
        cv2.ellipse(small, (centre_x // 4, centre_y // 4), (radius_x // 4, radius_y // 4),
                    0, 0, 360, (bgr(*colour) * strength).tolist(), -1, cv2.LINE_AA)
    small = cv2.GaussianBlur(small, (0, 0), 14)
    haze += cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)

    from_centre = ((x - width / 2) / (width * 0.62)) ** 2 + ((y - height / 2) / (height * 0.62)) ** 2
    return haze * np.clip(1 - 0.55 * from_centre, 0.25, 1)[..., None]


def make_card(path):
    """The middle of a painting at card size, mostly in browns, with a light edge."""
    painting = cv2.imread(str(path))
    if painting is None:
        raise OSError(f"could not read {path}")
    width, height = CARD_SIZE
    scale = max(width / painting.shape[1], height / painting.shape[0])
    size = (round(painting.shape[1] * scale), round(painting.shape[0] * scale))
    painting = cv2.resize(painting, size, interpolation=cv2.INTER_AREA)
    top, left = (size[1] - height) // 2, (size[0] - width) // 2
    painting = painting[top:top + height, left:left + width]

    gray = cv2.cvtColor(painting, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    dark, light = bgr(30, 20, 12), bgr(236, 200, 140)
    browns = dark + (light - dark) * gray[..., None]
    card = np.clip(browns * 0.82 + painting * 0.18, 0, 255).astype(np.uint8)
    cv2.rectangle(card, (0, 0), (width - 1, height - 1), (120, 150, 180), 1)
    cv2.line(card, (1, 1), (width - 2, 1), (200, 228, 245), 2)
    return cv2.convertScaleAbs(card, alpha=0.92, beta=6)


def card_corners(x, y, width, turn):
    """The corners of a card at x, y that is turned away: its far side is shorter."""
    height = width * 1.27
    half_width = width * (1 - 0.35 * abs(turn)) / 2
    far = height / 2 * (1 - 0.28 * abs(turn))
    left, right = (height / 2, far) if turn > 0 else (far, height / 2)
    return np.float32([
        [x - half_width, y - left], [x + half_width, y - right],
        [x + half_width, y + right], [x - half_width, y + left],
    ])


def add_card(background, card, corners, blur, opacity):
    """Lay a card over the background in perspective and out of focus."""
    width, height = CARD_SIZE
    flat = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    matrix = cv2.getPerspectiveTransform(flat, corners)
    layer = cv2.warpPerspective(card, matrix, SCREEN_SIZE).astype(np.float32)
    mask = cv2.warpPerspective(np.full((height, width), 1, np.float32), matrix, SCREEN_SIZE)
    layer = cv2.GaussianBlur(layer, (0, 0), blur)
    mask = cv2.GaussianBlur(mask, (0, 0), blur)
    if blur > 2:
        # Colour fringes of a lens: red and blue moved apart by a few pixels.
        layer[..., 2] = np.roll(layer[..., 2], 2, axis=1)
        layer[..., 0] = np.roll(layer[..., 0], -2, axis=1)
    mask = (mask * opacity)[..., None]
    return background * (1 - mask) + layer * mask


def add_ring(background, ring, paths):
    """Add cards on half a circle that comes from the back (top) to the front (bottom)."""
    rng = np.random.default_rng(ring["seed"])
    side = 1 if ring["side"] == "right" else -1
    # From the back to the front, so the nearer cards cover the farther ones.
    for angle in np.linspace(*ring["angles"], ring["count"]):
        across, depth = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        x = ring["centre"][0] + side * ring["radii"][0] * across
        y = ring["centre"][1] + ring["radii"][1] * depth
        width = ring["width"] * (1 + 0.45 * depth)
        corners = card_corners(x, y, width, -side * min(0.8, 0.8 * across))
        blur = 0.5 + abs(angle - ring["focus"]) / 7
        opacity = ring["opacity"] * (0.55 + 0.45 * (1 - abs(depth) / 2))
        card = make_card(paths[rng.integers(len(paths))])
        background = add_card(background, card, corners, blur, opacity)
    return background


def draw_background(name, paths):
    """The background of one screen."""
    background = draw_haze(SCREENS[name]["lights"])
    for ring in SCREENS[name]["rings"]:
        background = add_ring(background, ring, paths)
    # Film grain, and slightly brighter middle tones.
    background += np.random.default_rng(len(name)).normal(0, 3.2, background.shape[:2])[..., None]
    return 255 * (np.clip(background, 0, 255) / 255) ** 0.94


def main():
    """Draw and save the paper, the linen and the background of each screen."""
    paths = sorted(DATASET_DIR.glob("*/*.jpg"))
    if not paths:
        sys.exit(f"no paintings in {DATASET_DIR}: run scripts/prepare_dataset.py first")
    np.random.default_rng(CARDS_SEED).shuffle(paths)

    save("paper.jpg", draw_paper(), quality=82)
    save("linen.jpg", draw_linen(), quality=84)
    for name in SCREENS:
        save(f"{name}.jpg", draw_background(name, paths), quality=80)


if __name__ == "__main__":
    main()
