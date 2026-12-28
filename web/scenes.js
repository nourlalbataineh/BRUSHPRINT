// What each step of the analysis looks like.
//
// A scene is built once from the data of its step and returns a function
// draw(t), where t is the time in seconds since the step began. draw only
// depends on t, so pausing, running faster, replaying and showing the final
// frame are all the same call with another t. No scene invents a value: every
// number comes from the step data, the gallery listing or the model card.

import { STEP_SECONDS } from "./config.js";

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

const SVG = "http://www.w3.org/2000/svg";
export const PAINTERS = { van_gogh: "Van Gogh", monet: "Monet", rembrandt: "Rembrandt" };

// el("div", { class: "row", style: "..." }, "text", child, ...)
export function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    node.setAttribute(name, value);
  }
  node.append(...children);
  return node;
}

function draw(tag, attributes = {}, ...children) {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) {
    node.setAttribute(name, value);
  }
  node.append(...children);
  return node;
}

function drawing(...children) {
  return draw("svg", { class: "drawing", viewBox: "0 0 1440 900", "aria-hidden": "true" }, ...children);
}

const number = new Intl.NumberFormat("en-US");
const two = (value) => String(value).padStart(2, "0");
const percent = (value) => `${(100 * value).toFixed(1)}%`;
const at = (left, top, width) => `position:absolute;left:${left}px;top:${top}px;${width ? `width:${width}px;` : ""}`;

// How far a change that runs from second a to second b has come at time t,
// from 0 to 1, starting and ending slowly.
function between(t, a, b) {
  const x = Math.min(1, Math.max(0, (t - a) / (b - a)));
  return x * x * (3 - 2 * x);
}

export function imageAddress(paintingId) {
  return `images/${encodeURIComponent(paintingId)}.jpg`;
}

// The largest rectangle with the shape of size ([width, height]) centred in a box.
function fit(size, box) {
  const scale = Math.min(box.width / size[0], box.height / size[1]);
  const width = size[0] * scale;
  const height = size[1] * scale;
  return { left: box.left + (box.width - width) / 2, top: box.top + (box.height - height) / 2, width, height, scale };
}

const boxStyle = (box) => `left:${box.left}px;top:${box.top}px;width:${box.width}px;height:${box.height}px;`;

// ---------------------------------------------------------------------------
// Pieces shared by several scenes
// ---------------------------------------------------------------------------

const MAIN_BOX = { left: 74, top: 112, width: 600, height: 375 };

// Corner brackets around a rectangle.
function brackets(box, length, attributes) {
  const { left: x, top: y } = box;
  const right = x + box.width;
  const bottom = y + box.height;
  const path = `M ${x} ${y + length} L ${x} ${y} L ${x + length} ${y} M ${right - length} ${y} L ${right} ${y} L ${right} ${y + length} `
    + `M ${right} ${bottom - length} L ${right} ${bottom} L ${right - length} ${bottom} M ${x + length} ${bottom} L ${x} ${bottom} L ${x} ${bottom - length}`;
  return draw("path", { d: path, fill: "none", stroke: "#EFE4CF", ...attributes });
}

function grow(box, margin) {
  return { left: box.left - margin, top: box.top - margin, width: box.width + 2 * margin, height: box.height + 2 * margin };
}

function ringNode(x, y, radius) {
  return draw("g", { filter: "url(#glow)" },
    draw("circle", { cx: x, cy: y, r: radius, fill: "none", stroke: "#EFE4CF", "stroke-width": 1.1 }),
    draw("circle", { cx: x, cy: y, r: radius * 0.38, fill: "#E3AE57" }));
}

function title(step, name, badge, text) {
  return el("div", { style: `${at(74, 66)}display:flex;align-items:center;gap:16px` },
    el("div", { class: "tab-row" }, el("span", { class: "tab" }, `${two(step)} · ${name}`), el("span", { class: "badge" }, badge)),
    el("i", { style: "font-size:11px;color:var(--dim)" }, text));
}

// The main painting on the left, with images on top of each other.
function mainPicture(size, addresses, alt) {
  const box = fit(size, MAIN_BOX);
  const images = addresses.map((src) => el("img", { src, alt }));
  const picture = el("div", { class: "painting", style: boxStyle(box) }, ...images);
  const frame = drawing(brackets(grow(box, 8), 14, { "stroke-opacity": 0.5 }));
  return { box, images, picture, frame };
}

function under(left, right) {
  return el("div", { class: "label spread", style: at(74, 504, 600) }, el("span", {}, left), el("span", {}, right));
}

// A list of "label ... value" rows that appear one after the other.
function table(tab, rows) {
  const lines = rows.map(([name, value, gold]) => el("div", { class: "row" },
    el("span", {}, name), el("span", gold ? { class: "gold" } : {}, value)));
  const node = el("section", { style: `${at(708, 590, 344)}display:flex;flex-direction:column;gap:2px` },
    el("div", { class: "tab-row", style: "margin-bottom:8px" }, el("span", { class: "tab" }, tab)), ...lines);
  return {
    node,
    show(t, start, gap) {
      lines.forEach((line, k) => { line.style.opacity = between(t, start + k * gap, start + k * gap + 1); });
    },
  };
}

// The ring in the middle: a round picture inside two circles.
function ring(caption, ...content) {
  const label = el("div", { class: "label", style: `${at(700, 84, 360)}text-align:center` }, caption);
  const round = el("div", { class: "round" }, ...content);
  const lines = draw("svg", { width: 360, height: 360, viewBox: "0 0 360 360", style: "position:absolute;inset:0;overflow:visible" },
    draw("circle", { cx: 180, cy: 180, r: 128, fill: "none", stroke: "#EFE4CF", "stroke-opacity": 0.35, "stroke-width": 0.8 }),
    draw("circle", { cx: 180, cy: 180, r: 138, fill: "none", stroke: "#D6A05A", "stroke-opacity": 0.25, "stroke-width": 0.8 }),
    draw("g", { class: "turn" }, draw("circle", { cx: 180, cy: 180, r: 176, fill: "none", stroke: "#D6A05A", "stroke-opacity": 0.28, "stroke-dasharray": "1 7" })));
  return { label, lines, node: el("div", { style: `${at(700, 112, 360)}height:360px` }, round, lines) };
}

// The line from a point of the painting to the ring, and from the ring to the tree.
function connectors(x, y) {
  return [
    draw("path", { d: `M ${x} ${y} L ${x} 534 Q ${x} 548 ${x + 14} 548 L 866 548 Q 880 548 880 534 L 880 470`, fill: "none", stroke: "url(#fade-right)", filter: "url(#glow)" }),
    draw("path", { d: "M 1062 292 L 1088 292 Q 1104 292 1104 276 L 1104 144 Q 1104 128 1120 128 L 1222 128", fill: "none", stroke: "url(#fade-left)", "stroke-width": 0.9 }),
  ];
}

// ---------------------------------------------------------------------------
// The feature tree and its ledger (steps 0-5)
// ---------------------------------------------------------------------------

// Each node stands for the features whose names start with one of its prefixes.
const TREE = [
  { name: "COLOUR", letter: "C", top: 206, nodes: {
    HUE: ["image_hue"], SAT: ["image_saturation"], VAL: ["image_value"], GRY: ["image_gray", "image_dark", "image_bright"] } },
  { name: "TEXTURE", letter: "T", top: 346, nodes: {
    LBP: ["lbp_"], GLC: ["glcm_"], GB4: ["gabor_w4"], GB8: ["gabor_w8"] } },
  { name: "STROKES", letter: "S", top: 486, nodes: {
    HOG: ["hog_"], HAR: ["harris_"], EDG: ["edge_", "stroke_count", "stroke_area"],
    SHP: ["stroke_length", "stroke_width", "stroke_elongation", "stroke_pooled"], ORI: ["stroke_orientation"] } },
];

// Features per group, in the order of TREE, and all together.
const groupSizes = (card) => Object.values(card.feature_groups);
const featureCount = (card) => groupSizes(card).reduce((sum, size) => sum + size, 0);

const LOOKS = {
  wait: { fill: "rgba(15, 11, 8, 0.8)", stroke: "rgba(239, 228, 207, 0.55)", text: "#EFE4CF" },
  now: { fill: "#E3AE57", stroke: "#F0C982", text: "#24180A" },
  done: { fill: "#EFE4CF", stroke: "#EFE4CF", text: "#24180A" },
};

function treeNode(x, y, radius, text, size) {
  const circle = draw("circle", { cx: x, cy: y, r: radius, style: "transition:fill 1s,stroke 1s" });
  const label = draw("text", { x, y: y + 3, "text-anchor": "middle", "font-size": size, "font-weight": 500, "letter-spacing": 0.5, style: "transition:fill 1s" }, text);
  return {
    node: draw("g", {}, circle, label),
    look(state) {
      circle.setAttribute("fill", LOOKS[state].fill);
      circle.setAttribute("stroke", LOOKS[state].stroke);
      label.setAttribute("fill", LOOKS[state].text);
    },
  };
}

// show(states, count, now, text): states[k] is the look of group k or, as an
// array, of each of its nodes; count features are lit in the ledger, and the
// ones from now[0] to now[1] are being measured.
function featureTree(card) {
  const sizes = groupSizes(card);
  const total = featureCount(card);
  const parts = [];
  const groups = TREE.map((group) => {
    const x = Object.keys(group.nodes).length === 4 ? [1132, 1180, 1300, 1348] : [1112, 1152, 1292, 1332, 1372];
    const y = group.top + 50;
    const last = x[x.length - 1];
    parts.push(draw("path", { d: `M 1240 ${group.top + 20} Q 1240 ${y} 1220 ${y} L ${x[0]} ${y} M 1240 ${group.top + 20} Q 1240 ${y} 1260 ${y} L ${last} ${y}`, fill: "none", stroke: "#A3906F", "stroke-opacity": 0.6, "stroke-width": 0.9 }));
    const head = treeNode(1240, group.top, 11, group.letter, 10);
    const nodes = Object.keys(group.nodes).map((name, k) => treeNode(x[k], y, 13, name, 8));
    parts.push(head.node, ...nodes.map((node) => node.node));
    return { head, nodes };
  });
  const labels = TREE.map((group, k) => el("div", { class: "label", style: at(1262, group.top - 6) }, `${group.name} · ${sizes[k]}`));
  const cells = Array.from({ length: total }, () => el("div"));
  const count = el("span", { class: "bright" });
  const text = el("i", { style: "font-size:11px;line-height:1.5;color:var(--dim)" });
  const node = el("div", {},
    drawing(draw("path", { d: "M 1240 150 L 1240.01 600", stroke: "url(#fade-ends)", "stroke-width": 1.2 }), ringNode(1240, 128, 13), ...parts),
    el("div", { class: "label", style: at(1100, 84) }, "FEATURE TREE"),
    el("div", { class: "label bright", style: at(1262, 122) }, `${total} FEATURES`), ...labels,
    el("section", { style: `${at(1100, 610, 270)}display:flex;flex-direction:column;gap:14px` },
      el("div", { class: "label spread" }, el("span", {}, "FEATURE LEDGER"), el("span", {}, count, ` / ${total}`)),
      el("div", { class: "ledger" }, ...cells), text));
  return {
    node,
    show(states, lit, now, words) {
      groups.forEach((group, k) => {
        const looks = Array.isArray(states[k]) ? states[k] : group.nodes.map(() => states[k]);
        group.nodes.forEach((leaf, i) => leaf.look(looks[i]));
        group.head.look(looks.every((look) => look === "done") ? "done" : (looks.includes("now") || looks.includes("done") ? "now" : "wait"));
        labels[k].style.color = looks.includes("now") ? "var(--gold)" : (looks.includes("done") ? "var(--cream)" : "");
      });
      cells.forEach((cell, k) => { cell.className = k < lit ? "on" : (k >= now[0] && k < now[1] ? "now" : ""); });
      count.textContent = lit;
      text.textContent = words;
    },
  };
}

// ---------------------------------------------------------------------------
// Step 0: intake
// ---------------------------------------------------------------------------

function readWith(data) {
  if (data.decoder === "libjpeg-turbo") {
    return "libjpeg-turbo";
  }
  return data.format === "PNG" ? "Pillow · PNG" : `Pillow · ${data.mode} ${data.format}`;
}

// Said on the screen whenever the photo was not read by the JPEG decoder.
function decoderNote(data) {
  if (data.decoder === "libjpeg-turbo") {
    return "";
  }
  if (data.format === "PNG") {
    return "PNG file, read with Pillow";
  }
  return `${data.mode} ${data.format}: the JPEG decoder cannot read it, so Pillow did; its colours can differ slightly from the desktop version`;
}

function intakeScene({ step, card }) {
  const { data, urls } = step;
  const main = mainPicture([data.width, data.height], [urls.photo], "Your image");
  const middle = ring("YOUR PAINTING", el("img", { src: urls.photo, alt: "" }));
  const tree = featureTree(card);
  const rows = table("THE FILE", [
    ["NAME", data.file_name.length > 28 ? `${data.file_name.slice(0, 25)}...` : data.file_name],
    ["SIZE", `${(data.bytes / 1e6).toFixed(2)} MB`],
    ["READ WITH", readWith(data)],
    ["SHORTER SIDE", `${number.format(data.short_side)} px`],
    ["WITHOUT ITS BORDER", `${number.format(data.short_side_after_crop)} px · needs ${number.format(data.short_side_needed)}`],
    ["PAINTER ANALYSIS", data.painter_possible ? "possible" : "needs a larger image", true],
  ]);
  const stats = el("section", { style: `${at(74, 612, 600)}display:grid;grid-template-columns:repeat(3,1fr)` },
    ...[["WIDTH", number.format(data.width)], ["HEIGHT", number.format(data.height)], ["MEGAPIXELS", (data.width * data.height / 1e6).toFixed(1)]]
      .map(([name, value]) => el("div", { class: "stat" }, el("span", {}, name), el("span", {}, value))));
  const noteText = data.painter_possible ? decoderNote(data)
    : "This photo is too small for the painter analysis, so only the recognition runs.";
  const note = el("div", { class: "note", style: at(74, 690, 600) }, noteText);
  const x = main.box.left + main.box.width / 2;
  const node = drawing(ringNode(x, 98, 7), ...connectors(x, main.box.top + main.box.height));

  return {
    nodes: [title(0, "INTAKE", "00", "the image as it arrived"), main.picture, main.frame, node, under("THE ORIGINAL FILE", `${number.format(data.width)} × ${number.format(data.height)} PX`),
      middle.label, middle.node, stats, note, rows.node, tree.node],
    draw(t) {
      const arrive = between(t, 0, 2.6);
      main.picture.style.transform = `translate(${(1 - arrive) * 420}px, ${(1 - arrive) * -60}px) rotate(${(1 - arrive) * 7}deg) scale(${0.55 + 0.45 * arrive})`;
      main.frame.style.opacity = node.style.opacity = between(t, 2.2, 3.4);
      middle.node.style.opacity = between(t, 2.6, 4);
      stats.style.opacity = between(t, 3, 4.2);
      note.style.opacity = between(t, 4, 5.2);
      rows.show(t, 2.4, 0.4);
      tree.show(["wait", "wait", "wait"], 0, [0, 0], "waiting for the image");
    },
  };
}

// ---------------------------------------------------------------------------
// Step 1: preprocessing
// ---------------------------------------------------------------------------

function preprocessingScene({ step, steps, card }) {
  const { data, urls } = step;
  const main = mainPicture(data.before, [steps[0].urls.photo], "Your image");
  const { box } = main;
  const side = data.border_percent / 100;
  const inner = { left: box.left + box.width * side, top: box.top + box.height * side, width: box.width * (1 - 2 * side), height: box.height * (1 - 2 * side) };
  // Four dark bands close over the border that is cut off.
  const bands = ["left:0;top:0;width:100%", "left:0;bottom:0;width:100%", "left:0;top:0;height:100%", "right:0;top:0;height:100%"]
    .map((place) => el("div", { style: `position:absolute;background:rgba(15,11,8,0.8);${place}` }));
  main.picture.append(...bands);
  const cutFrame = drawing(brackets(inner, 16, { stroke: "#F0C982", "stroke-width": 1.4, filter: "url(#glow)" }));
  const resized = el("div", { class: "painting", style: boxStyle(inner) }, el("img", { src: urls.resized, alt: "Resized image" }));

  const channels = [["hue", "HUE"], ["saturation", "SATURATION"], ["value", "VALUE"], ["gray", "GRAY"]];
  const cardBox = { left: 0, top: 0, width: 138, height: 130 };
  const cards = channels.map(([name, label], k) => {
    const place = fit(data.resized, cardBox);
    return el("div", { style: at(74 + k * 154, 596, 138) },
      el("div", { style: "position:relative;height:130px" }, el("div", { class: "painting", style: `${boxStyle(place)}box-shadow:0 12px 24px rgba(0,0,0,0.5)` }, el("img", { src: urls[name], alt: `${label} channel` }))),
      el("div", { class: "label", style: "margin-top:10px;text-align:center" }, label));
  });
  const inRing = channels.map(([name]) => el("img", { src: urls[name], alt: "" }));
  const middle = ring("CHANNELS", el("img", { src: urls.resized, alt: "" }), ...inRing);
  const tree = featureTree(card);
  const [colour] = groupSizes(card);
  const size = ([width, height]) => `${number.format(width)} × ${number.format(height)}`;
  const rows = table("THE IMAGE · PREPARED", [
    ["ORIGINAL", `${size(data.before)} px`],
    ["BORDER REMOVED", `${data.border_percent}% on every side`],
    ["AFTER THE CROP", `${size(data.cropped)} px`],
    ["RESIZED", `${size(data.resized)} px`, true],
    ["COLOUR SPACES", "HSV · grayscale"],
  ]);
  return {
    nodes: [title(1, "PREPROCESSING", "01", "one consistent input for every painting"), main.picture, main.frame, cutFrame, resized,
      drawing(...connectors(box.left + box.width / 2, box.top + box.height)), under(`${data.border_percent}% BORDER REMOVED · RESIZED`, `${size(data.resized)} PX`),
      middle.label, middle.node, ...cards, rows.node, tree.node],
    draw(t) {
      const cut = 100 * side * between(t, 0.8, 3.4);
      bands[0].style.height = bands[1].style.height = `${cut}%`;
      bands[2].style.width = bands[3].style.width = `${cut}%`;
      cutFrame.style.opacity = between(t, 2.4, 3.6);
      const shrink = between(t, 4, 6);
      resized.style.opacity = between(t, 3.6, 4.6);
      main.picture.style.opacity = 1 - between(t, 4, 5.4);
      resized.style.transform = `scale(${1.04 - 0.04 * shrink})`;
      cards.forEach((card, k) => {
        const come = between(t, 5.2 + k * 0.9, 7 + k * 0.9);
        card.style.opacity = come;
        card.style.transform = `translate(${(1 - come) * (200 - k * 60)}px, ${(1 - come) * -90}px) rotate(${(1 - come) * (6 - k * 3)}deg)`;
      });
      inRing.forEach((image, k) => { image.style.opacity = between(t, 5.6 + k * 1.3, 6.8 + k * 1.3); });
      const shown = Math.min(4, Math.max(0, Math.floor((t - 5.9) / 1.3) + 1));
      middle.label.textContent = shown === 0 ? "RESIZED IMAGE" : `CHANNEL · ${channels[shown - 1][1]}`;
      rows.show(t, 1, 1.6);
      tree.show([t > 8 ? "now" : "wait", "wait", "wait"], 0, [0, t > 8 ? colour : 0], t > 8 ? "colour measuring" : "waiting for the channels");
    },
  };
}

// ---------------------------------------------------------------------------
// Step 2: patches
// ---------------------------------------------------------------------------

function patchBox(box, candidate, patchSize, scale) {
  return { left: box.left + candidate.column * scale, top: box.top + candidate.row * scale, width: patchSize * scale, height: patchSize * scale };
}

function patchesScene({ step, card }) {
  const { data, urls } = step;
  const main = mainPicture(data.size, [urls.gray], "Grayscale image");
  main.picture.append(el("div", { class: "shade" }));
  const candidates = [...data.accepted.map((c) => ({ ...c, kept: true })), ...data.rejected.map((c) => ({ ...c, kept: false }))]
    .sort((a, b) => a.draw - b.draw);
  // The draws share the first 8.4 seconds; each one takes 1 second to appear.
  const gap = 8.4 / candidates.length;
  const marks = candidates.map((candidate) => {
    const box = patchBox(main.box, candidate, data.patch_size, main.box.scale);
    const index = data.accepted.findIndex((c) => c.draw === candidate.draw) + 1;
    const mark = draw("g", {}, brackets(box, 10, candidate.kept ? { stroke: "#F3E9D6", "stroke-width": 1.4 } : { stroke: "#C98A55", "stroke-width": 1, "stroke-dasharray": "3 3" }));
    if (candidate.kept) {
      mark.append(draw("text", { x: box.left + 4, y: box.top + 11, "font-size": 8, "letter-spacing": 1, fill: "#EFE4CF" }, two(index)));
    }
    return mark;
  });

  // The candidate being judged, enlarged in the ring.
  const crop = el("div", { class: "crop", style: `background:url("${urls.gray}");background-size:${240 * data.size[0] / data.patch_size}px ${240 * data.size[1] / data.patch_size}px` });
  const middle = ring("CANDIDATE", crop);
  const highest = Math.max(...data.accepted.map((c) => c.texture), data.min_gradient);
  const height = (value) => Math.round(value / highest * 90);
  const bars = data.accepted.map((c, k) => el("div", { style: `width:32px;display:flex;flex-direction:column;align-items:center;gap:6px;transform-origin:bottom` },
    el("span", { style: "font-size:10px" }, c.texture.toFixed(0)),
    el("div", { style: `width:32px;height:${height(c.texture)}px;background:linear-gradient(180deg,rgba(239,228,207,0.6),rgba(239,228,207,0.06));border-top:1px solid rgba(239,228,207,0.9)` })));
  const chart = el("section", { style: at(74, 596, 600) },
    el("div", { class: "label spread" }, el("span", {}, "MEAN GRADIENT OF EACH KEPT PATCH"), el("span", {}, `MINIMUM ${data.min_gradient}`)),
    el("div", { style: "position:relative;height:140px;display:flex;align-items:flex-end;gap:18px;background:var(--hairline)" }, ...bars,
      el("div", { style: `position:absolute;left:0;right:0;bottom:${height(data.min_gradient)}px;border-top:1px dashed var(--gold)` })),
    el("div", { style: "display:flex;gap:18px;margin-top:10px" }, ...bars.map((_, k) => el("span", { class: "label", style: "width:32px;text-align:center;font-size:8px" }, two(k + 1)))));

  const flat = data.rejected.filter((c) => c.reason === "flat").length;
  const value = { draw: el("span"), texture: el("span"), verdict: el("span", { class: "gold" }), kept: el("span"), refused: el("span") };
  const rows = table("PATCH PLACEMENT", []);
  rows.node.append(...[["DRAW", value.draw], ["MEAN GRADIENT", value.texture], ["DECISION", value.verdict], ["KEPT", value.kept], ["REJECTED", value.refused],
    ["RULES", el("span", {}, `gradient ≥ ${data.min_gradient} · overlap ≤ ${100 * data.max_overlap}%`)]]
    .map(([name, node]) => el("div", { class: "row" }, el("span", {}, name), node)));
  const tree = featureTree(card);
  const [colour] = groupSizes(card);
  return {
    nodes: [title(2, "PATCHES", two(data.accepted.length), "random positions, kept only on textured and different places"), main.picture, main.frame,
      drawing(...marks), under(`${data.accepted.length} PATCHES · ${data.patch_size} PX`, `GRAY · ${number.format(data.size[0])} × ${number.format(data.size[1])} PX`),
      middle.label, middle.node, chart, rows.node, tree.node],
    draw(t) {
      const start = (k) => 0.4 + k * gap;
      marks.forEach((mark, k) => {
        const appear = between(t, start(k), start(k) + 1);
        if (candidates[k].kept) {
          mark.setAttribute("opacity", appear);
          return;
        }
        const leave = between(t, start(k) + 0.8, start(k) + 2);
        mark.setAttribute("opacity", 0.8 * appear * (1 - leave));
        // One that overlaps drifts away; a flat one only fades.
        mark.setAttribute("transform", candidates[k].reason === "overlap" ? `translate(${18 * leave} ${-14 * leave})` : "");
      });
      const current = Math.min(candidates.length - 1, Math.max(0, Math.floor((t - 0.4) / gap)));
      const candidate = candidates[current];
      const zoom = 240 / data.patch_size;
      crop.style.backgroundPosition = `${-candidate.column * zoom}px ${-candidate.row * zoom}px`;
      middle.label.textContent = `CANDIDATE ${two(candidate.draw + 1)} OF ${candidates.length}`;
      value.draw.textContent = `${candidate.draw + 1} of ${candidates.length}`;
      value.texture.textContent = candidate.texture.toFixed(1);
      value.verdict.textContent = candidate.kept ? (candidate.reason ? "kept · to fill 12" : "kept")
        : (candidate.reason === "flat" ? "rejected · too flat" : "rejected · overlaps");
      const seen = candidates.slice(0, current + 1);
      const kept = seen.filter((c) => c.kept).length;
      value.kept.textContent = `${kept} of ${data.accepted.length}`;
      value.refused.textContent = `${seen.length - kept} of ${data.rejected.length} · ${flat} flat`;
      bars.forEach((bar, k) => {
        const position = candidates.findIndex((c) => c.draw === data.accepted[k].draw);
        const rise = between(t, start(position) + 0.3, start(position) + 1.4);
        bar.style.opacity = rise;
        bar.style.transform = `scaleY(${rise})`;
      });
      tree.show(["now", "wait", "wait"], 0, [0, colour], "colour measuring · texture and strokes waiting for the patches");
    },
  };
}

// ---------------------------------------------------------------------------
// Step 3: CLAHE
// ---------------------------------------------------------------------------

function claheScene({ step, steps, card }) {
  const { data, urls } = step;
  const size = steps[1].data.resized;
  const main = mainPicture(size, [urls.gray], "Grayscale image");
  main.images[0].style.filter = "grayscale(1)";
  // The equalized image is uncovered tile by tile, along the diagonals.
  const tiles = [];
  for (let row = 0; row < data.tiles; row++) {
    for (let column = 0; column < data.tiles; column++) {
      const part = 100 / data.tiles;
      const last = data.tiles - 1;
      const tile = el("div", { style: `position:absolute;left:${column * part}%;top:${row * part}%;width:${part + 0.1}%;height:${part + 0.1}%;background:url("${urls.clahe}") ${column / last * 100}% ${row / last * 100}% / ${data.tiles * 100}% ${data.tiles * 100}%` });
      const edge = el("div", { style: "position:absolute;inset:0;border:1px solid rgba(240,201,130,0.8)" });
      tile.append(edge);
      tiles.push({ tile, edge, turn: row + column });
      main.picture.append(tile);
    }
  }
  const whole = el("img", { src: urls.clahe, alt: "Image after CLAHE" });
  main.picture.append(whole);

  const after = el("img", { src: urls.clahe, alt: "" });
  const before = el("img", { src: urls.gray, alt: "", style: "filter:grayscale(1)" });
  const middle = ring("BEFORE | AFTER", before, after);
  const highest = Math.max(...data.before, ...data.after);
  const makeBars = (values, colour) => values.map((value) => el("div", { style: `flex:1;height:${100 * value / highest}%;background:${colour};transform-origin:bottom` }));
  const barsBefore = makeBars(data.before, "rgba(239,228,207,0.34)");
  const barsAfter = makeBars(data.after, "rgba(227,174,87,0.62)");
  const layer = (bars) => el("div", { style: "position:absolute;inset:0;display:flex;align-items:flex-end;gap:2px" }, ...bars);
  const chart = el("section", { style: at(74, 596, 600) },
    el("div", { class: "label spread", style: "margin-bottom:12px" }, el("span", {}, "GRAY LEVEL HISTOGRAM"), el("span", {}, el("span", { class: "bright" }, "BEFORE"), " · ", el("span", { class: "gold" }, "AFTER"))),
    el("div", { style: "position:relative;height:130px;background:var(--hairline)" }, layer(barsBefore), layer(barsAfter)),
    el("div", { class: "label spread", style: "margin-top:8px" }, el("span", {}, "0"), el("span", {}, "255")));
  const rows = table("CLAHE · MEASURED", [
    ["TILES", `${data.tiles} × ${data.tiles}`],
    ["CLIP LIMIT", data.clip_limit.toFixed(1)],
    ["CONTRAST BEFORE", `${data.std_before.toFixed(1)} std`],
    ["CONTRAST AFTER", `${data.std_after.toFixed(1)} std`, true],
  ]);
  const tree = featureTree(card);
  const [colour] = groupSizes(card);
  return {
    nodes: [title(3, "FILTERING · CLAHE", "03", "contrast equalized tile by tile, so dark areas show their brushwork"), main.picture, main.frame,
      drawing(...connectors(main.box.left + main.box.width / 2, main.box.top + main.box.height)), under("CONTRAST LIMITED ADAPTIVE EQUALIZATION", `${number.format(size[0])} × ${number.format(size[1])} PX`),
      middle.label, middle.node, chart, rows.node, tree.node],
    draw(t) {
      const turns = 2 * data.tiles - 1;
      for (const { tile, edge, turn } of tiles) {
        const begin = 1 + turn * (6 / turns);
        tile.style.opacity = between(t, begin, begin + 1.2);
        edge.style.opacity = 1 - between(t, begin + 0.8, begin + 2);
      }
      whole.style.opacity = between(t, 8.4, 9.4);
      // The right half of the ring turns to the equalized image.
      after.style.clipPath = `inset(0 0 0 ${100 - 50 * between(t, 2, 5)}%)`;
      barsBefore.forEach((bar, k) => { bar.style.transform = `scaleY(${between(t, 0.4 + k * 0.03, 1.6 + k * 0.03)})`; });
      barsAfter.forEach((bar, k) => { bar.style.transform = `scaleY(${between(t, 4.5 + k * 0.06, 6 + k * 0.06)})`; });
      rows.show(t, 1, 1.8);
      tree.show(["done", "wait", "wait"], colour, [0, 0], "colour ready · texture and strokes waiting");
    },
  };
}

// ---------------------------------------------------------------------------
// Step 4: segmentation
// ---------------------------------------------------------------------------

function directionBins(svg) {
  // The 8 direction bins twice around the ring: a stroke has no front or back.
  return Array.from({ length: 16 }, (_, k) => {
    const angle = k * 22.5 * Math.PI / 180;
    const x = 180 + 162 * Math.cos(angle);
    const y = 180 + 162 * Math.sin(angle);
    const circle = draw("circle", { cx: x, cy: y, r: 13, "stroke-width": 1 });
    const text = draw("text", { x, y: y + 3, "text-anchor": "middle", "font-size": 9, "font-weight": 500 });
    svg.append(circle, text);
    return (share, strongest) => {
      const isPeak = share === strongest && share > 0;
      const isStrong = share >= 0.125;  // more than an equal share of 8 bins
      circle.setAttribute("fill", isPeak ? "#E3AE57" : (isStrong ? "#EFE4CF" : "rgba(15, 11, 8, 0.75)"));
      circle.setAttribute("stroke", isPeak ? "#F0C982" : "rgba(239, 228, 207, 0.75)");
      text.setAttribute("fill", isStrong || isPeak ? "#24180A" : "#EFE4CF");
      text.textContent = Math.round(100 * share);
    };
  });
}

function segmentationScene({ step, steps, card }) {
  const { data, urls } = step;
  const placed = steps[2].data;
  const main = mainPicture(placed.size, [steps[3].urls.clahe], "Image after CLAHE");
  main.picture.append(el("div", { class: "shade" }));
  const boxes = placed.accepted.map((c) => patchBox(main.box, c, placed.patch_size, main.box.scale));
  const outlines = boxes.map((box, k) => draw("g", {}, brackets(box, 10, { stroke: "#F3E9D6", "stroke-opacity": 0.95, "stroke-width": 1.2 }),
    draw("text", { x: box.left + 4, y: box.top + 11, "font-size": 8, "letter-spacing": 1, fill: "#EFE4CF" }, two(k + 1))));
  const spot = draw("rect", { width: boxes[0].width, height: boxes[0].height, fill: "#E3AE57", "fill-opacity": 0.12, stroke: "#F0C982", "stroke-width": 1.6, filter: "url(#glow-strong)" });
  const link = connectors(0, 0);

  const layers = data.patches.map((patch, k) => {
    const image = el("img", { src: urls[`patch_${two(k)}`], alt: "" });
    const edges = el("img", { src: urls[`edges_${two(k)}`], alt: "" });
    const closed = el("img", { src: urls[`closed_${two(k)}`], alt: "" });
    const ellipses = draw("svg", { viewBox: `0 0 ${placed.patch_size} ${placed.patch_size}`, style: "position:absolute;inset:0;width:100%;height:100%" },
      ...patch.ellipses.map(([x, y, a, b, angle]) => draw("ellipse", { cx: x, cy: y, rx: a, ry: b, transform: `rotate(${angle} ${x} ${y})`, fill: "none", stroke: "#FFF1D2", "stroke-width": 1 })));
    return { image, edges, closed, ellipses, node: el("div", { style: "position:absolute;inset:0" }, image, edges, closed, ellipses) };
  });
  const middle = ring("STROKE DIRECTIONS", ...layers.map((layer) => layer.node));
  const bins = directionBins(middle.lines);

  const highest = Math.max(1, ...data.patches.map((patch) => patch.strokes));
  const soFar = el("span", { class: "bright" });
  const bars = data.patches.map((patch) => {
    const count = el("span", { style: "font-size:10px" }, patch.strokes);
    const bar = el("div", { style: `width:32px;height:${Math.round(patch.strokes / highest * 84)}px;transform-origin:bottom` });
    return { count, bar, node: el("div", { style: "width:32px;display:flex;flex-direction:column;align-items:center;gap:6px" }, count, bar) };
  });
  const chart = el("section", { style: `${at(74, 596, 600)}display:flex;flex-direction:column;gap:12px` },
    el("div", { class: "label spread" }, el("span", {}, "STROKES PER PATCH"), el("span", {}, soFar, " SO FAR")),
    el("div", { style: "height:128px;display:flex;align-items:flex-end;gap:18px;background:var(--hairline)" }, ...bars.map((bar) => bar.node)),
    el("div", { style: "display:flex;gap:18px" }, ...bars.map((_, k) => el("span", { class: "label", style: "width:32px;text-align:center;font-size:8px;letter-spacing:0.1em" }, two(k + 1)))));

  const tab = el("span", { class: "tab" });
  const values = Array.from({ length: 6 }, () => el("span"));
  values[3].className = "gold";
  const names = ["CANNY THRESHOLDS", "EDGE PIXELS", "CLOSING", "STROKES KEPT", "LENGTH · MEDIAN", "ELONGATION · MEDIAN"];
  const rows = el("section", { style: `${at(708, 590, 344)}display:flex;flex-direction:column;gap:2px` },
    el("div", { class: "tab-row", style: "margin-bottom:8px" }, tab),
    ...names.map((name, k) => el("div", { class: "row" }, el("span", {}, name), values[k])));
  const tree = featureTree(card);
  const [colour, texture, strokes] = groupSizes(card);
  const count = data.patches.length;
  const each = (STEP_SECONDS[4] - 1.6) / count;
  const badge = title(4, "SEGMENTATION", "01", "strokes are the regions enclosed by the Canny edges after closing");
  return {
    nodes: [badge, main.picture, main.frame, drawing(...outlines, spot, ...link), under(`${count} PATCHES · ${placed.patch_size} PX · TEXTURED ONLY`, `CLAHE · ${number.format(placed.size[0])} × ${number.format(placed.size[1])} PX`),
      middle.label, middle.node, chart, rows, tree.node],
    draw(t) {
      const position = Math.min(count - 0.001, t / each);
      const k = Math.floor(position);
      const all = t >= each * count;
      const patch = data.patches[k];
      const box = boxes[k];
      // The marker glides from the previous patch to this one.
      const from = boxes[Math.max(0, k - 1)];
      const move = between(position - k, 0, 0.6);
      const x = from.left + (box.left - from.left) * move;
      const y = from.top + (box.top - from.top) * move;
      spot.setAttribute("x", x);
      spot.setAttribute("y", y);
      const cx = x + box.width / 2;
      const bottom = y + box.height;
      link[0].setAttribute("d", `M ${cx} ${bottom} L ${cx} 534 Q ${cx} 548 ${cx + 14} 548 L 866 548 Q 880 548 880 534 L 880 470`);
      layers.forEach((layer, i) => {
        // Each patch stays until the next one has faded in over it.
        layer.node.style.opacity = i > k ? 0 : between(t, i * each, i * each + 0.6);
        layer.node.style.display = i < k - 1 || i > k ? "none" : "";
        const own = t - i * each;
        layer.edges.style.opacity = between(own, 0.2, 0.8) * (1 - 0.6 * between(own, 0.5, 1.1));
        layer.closed.style.opacity = 0.8 * between(own, 0.4, 1);
        layer.ellipses.style.opacity = 0.75 * between(own, 0.5, 1.1);
      });
      const directions = all ? data.directions : patch.directions;
      bins.forEach((set, i) => set(directions[i % 8], Math.max(...directions)));
      middle.label.textContent = all ? `STROKE DIRECTIONS · ALL ${count} PATCHES · %` : `STROKE DIRECTIONS · PATCH ${two(k + 1)} · %`;
      badge.querySelector(".badge").textContent = two(k + 1);
      bars.forEach(({ count: label, bar }, i) => {
        const now = i === k && !all;
        const rise = between(t, i * each + 0.3, i * each + 1.1);
        label.style.opacity = rise;
        label.style.color = now ? "var(--gold)" : "";
        bar.style.transform = `scaleY(${rise})`;
        bar.style.background = now ? "linear-gradient(180deg,rgba(227,174,87,0.95),rgba(227,174,87,0.15))" : "linear-gradient(180deg,rgba(239,228,207,0.6),rgba(239,228,207,0.06))";
        bar.style.borderTop = `1px solid ${now ? "#F0C982" : "rgba(239,228,207,0.9)"}`;
      });
      soFar.textContent = number.format(data.patches.slice(0, k + 1).reduce((sum, p) => sum + p.strokes, 0));
      tab.textContent = `PATCH ${two(k + 1)} · MEASURED`;
      const pixels = placed.patch_size * placed.patch_size;
      values[0].textContent = `low ${patch.low} · high ${patch.high}`;
      values[1].textContent = `${number.format(patch.edge_pixels)} · ${percent(patch.edge_pixels / pixels)}`;
      values[2].textContent = `${data.closing_kernel} × ${data.closing_kernel} · ${data.closing_iterations} pass`;
      values[3].textContent = `${patch.strokes} · ${data.min_area}–${number.format(data.max_area)} px`;
      values[4].textContent = patch.length_median == null ? "none" : `${patch.length_median.toFixed(1)} px`;
      values[5].textContent = patch.elongation_median == null ? "none" : patch.elongation_median.toFixed(2);
      const measuring = colour + texture + Math.round(strokes * (k + 1) / count);
      tree.show(["done", "wait", "now"], colour, [colour + texture, measuring], "colour ready · texture waiting · strokes measuring");
    },
  };
}

// ---------------------------------------------------------------------------
// Step 5: features
// ---------------------------------------------------------------------------

function shortValue(value) {
  return Math.abs(value) >= 100 ? value.toFixed(0) : value.toPrecision(3);
}

function featuresScene({ step, steps, card }) {
  const { features } = step.data;
  const placed = steps[2].data;
  const main = mainPicture(placed.size, [steps[1].urls.resized, steps[3].urls.clahe], "The prepared image");
  main.picture.append(el("div", { class: "shade" }));
  const outlines = drawing(...placed.accepted.map((c) => brackets(patchBox(main.box, c, placed.patch_size, main.box.scale), 10, { "stroke-width": 1.1 })));
  const count = el("div", { class: "gold", style: "position:absolute;left:0;right:0;top:78px;text-align:center;font-size:64px;font-weight:300;line-height:1" });
  const group = el("div", { class: "label", style: "position:absolute;left:0;right:0;top:158px;text-align:center" });
  const middle = ring("FEATURES MEASURED", count, group);

  // Each bar is a feature, up or down from the average train painting.
  const limit = 3;
  const bars = features.map((feature) => {
    const size = Math.min(limit, Math.abs(feature.standard)) / limit * 62;
    const up = feature.standard >= 0;
    return el("div", { style: `flex:1;height:${size}px;transform-origin:${up ? "bottom" : "top"};margin-${up ? "bottom" : "top"}:62px;align-self:${up ? "flex-end" : "flex-start"};background:${up ? "rgba(227,174,87,0.85)" : "rgba(239,228,207,0.55)"}` });
  });
  const chart = el("section", { style: at(74, 596, 600) },
    el("div", { class: "label spread", style: "margin-bottom:14px" }, el("span", {}, "COMPARED WITH THE AVERAGE TRAIN PAINTING"), el("span", {}, "± 3 STD")),
    el("div", { style: "position:relative;height:124px;display:flex;gap:1px" }, ...bars, el("div", { style: "position:absolute;left:0;right:0;top:62px;border-top:1px solid rgba(214,160,90,0.4)" })),
    el("div", { class: "label spread", style: "margin-top:10px" }, el("span", {}, "COLOUR"), el("span", {}, "TEXTURE"), el("span", {}, "EDGES AND STROKES")));
  const lines = Array.from({ length: 6 }, () => ({ name: el("span", { style: "letter-spacing:0.06em" }), value: el("span") }));
  const rows = el("section", { style: `${at(708, 590, 344)}display:flex;flex-direction:column;gap:2px` },
    el("div", { class: "tab-row", style: "margin-bottom:8px" }, el("span", { class: "tab" }, "FEATURE VALUES")),
    ...lines.map(({ name, value }) => el("div", { class: "row" }, name, value)));
  const tree = featureTree(card);
  const [colour] = groupSizes(card);
  // For each tree node, the position of its last feature in the list.
  const lastOf = TREE.map((branch) => Object.values(branch.nodes).map((prefixes) =>
    features.reduce((last, feature, k) => (prefixes.some((prefix) => feature.name.startsWith(prefix)) ? k : last), -1)));
  const seconds = STEP_SECONDS[5] - 2.5;
  const colourSeconds = seconds * colour / features.length;
  return {
    nodes: [title(5, "FEATURES", String(features.length), "one row of numbers describes the painting"), main.picture, main.frame, outlines,
      drawing(...connectors(main.box.left + main.box.width / 2, main.box.top + main.box.height)), under("COLOUR FROM THE WHOLE IMAGE", "TEXTURE AND STROKES FROM THE PATCHES"),
      middle.label, middle.node, chart, rows, tree.node],
    draw(t) {
      const ready = Math.min(features.length, Math.max(0, Math.floor((t - 0.6) / seconds * features.length)));
      const current = features[Math.max(0, ready - 1)];
      const inGroup = step.data.groups[current.group].split(" (")[0].toUpperCase();
      count.textContent = ready;
      group.textContent = inGroup;
      // Colour is measured on the colour image, the rest on the CLAHE patches.
      main.images[1].style.opacity = outlines.style.opacity = between(t, 0.6 + colourSeconds, 2.2 + colourSeconds);
      bars.forEach((bar, k) => {
        const begin = 0.6 + seconds * k / features.length;
        bar.style.transform = `scaleY(${between(t, begin, begin + 1)})`;
      });
      lines.forEach(({ name, value }, k) => {
        const feature = features[Math.max(0, ready - 6) + k];
        const known = Math.max(0, ready - 6) + k < ready;
        name.textContent = known ? feature.name : "·";
        value.textContent = known ? shortValue(feature.value) : "";
      });
      const states = lastOf.map((nodes) => nodes.map((last, k) => {
        const first = k === 0 ? Math.min(...nodes) - 1 : nodes[k - 1];
        return ready > last ? "done" : (ready > first && ready > 0 ? "now" : "wait");
      }));
      tree.show(states, ready, [ready, ready + 3], ready === features.length ? "all features ready" : `measuring ${current.name}`);
    },
  };
}

// ---------------------------------------------------------------------------
// Steps 6 and 8: match lines between the photo and a painting
// ---------------------------------------------------------------------------

// pairs are x, y in the photo and x, y in the painting, in pixels of the
// images SIFT worked on.
function matchLines(pairs, photoBox, photoSize, paintingBox, paintingSize) {
  return pairs.map(([x1, y1, x2, y2]) => {
    const from = { x: photoBox.left + x1 / photoSize[0] * photoBox.width, y: photoBox.top + y1 / photoSize[1] * photoBox.height };
    const to = { x: paintingBox.left + x2 / paintingSize[0] * paintingBox.width, y: paintingBox.top + y2 / paintingSize[1] * paintingBox.height };
    const line = draw("line", { x1: from.x, y1: from.y, x2: to.x, y2: to.y, stroke: "#F0C982", "stroke-opacity": 0.38, "stroke-width": 0.7 });
    const end = draw("circle", { cx: to.x, cy: to.y, r: 1.5, fill: "#F0C982" });
    return {
      node: draw("g", {}, line, end, draw("circle", { cx: from.x, cy: from.y, r: 1.5, fill: "#F0C982" })),
      show(part) {
        line.setAttribute("x2", from.x + (to.x - from.x) * part);
        line.setAttribute("y2", from.y + (to.y - from.y) * part);
        end.setAttribute("opacity", part);
      },
    };
  });
}

function describe(painting) {
  return `${painting.artist}, ${painting.title}`;
}

function recognitionScene({ step, gallery }) {
  const { data, urls } = step;
  const best = gallery.get(data.candidates[0].painting_id);
  const main = mainPicture(data.photo_size, [urls.photo], "Your image");
  const paintingBox = fit(best.size, { left: 760, top: 112, width: 600, height: 375 });
  const painting = el("div", { class: "painting", style: boxStyle(paintingBox) }, el("img", { src: imageAddress(best.id), alt: describe(best) }));
  const frame = drawing(brackets(grow(paintingBox, 8), 14, { stroke: data.recognised ? "#F0C982" : "#EFE4CF", "stroke-opacity": 0.7 }));
  const caption = el("div", { class: "label spread", style: at(760, 504, 600) }, el("span", {}, data.recognised ? "BEST MATCH" : "CLOSEST CANDIDATE, REJECTED"), el("span", {}, best.title.slice(0, 44).toUpperCase()));
  const lines = matchLines(data.pairs, main.box, data.photo_size, paintingBox, best.size);

  const cards = data.candidates.map(({ painting_id: id, inliers }, k) => {
    const entry = gallery.get(id);
    const count = el("span", { style: `font-size:26px;font-weight:300;line-height:1;color:${k === 0 && data.recognised ? "var(--gold)" : "var(--cream)"}` });
    return { inliers, count, node: el("div", { class: `candidate${k === 0 && data.recognised ? " best" : ""}`, style: `${at(74 + k * 122, 600, 110)}display:flex;flex-direction:column;gap:12px` },
      el("img", { src: imageAddress(id), alt: describe(entry), style: "width:78px;height:98px" }),
      el("div", { style: "display:flex;align-items:baseline;gap:8px" }, count, el("span", { class: "label" }, two(k + 1))),
      el("i", { style: "font-size:10px;line-height:1.35;color:var(--dim)" }, entry.title.length > 30 ? `${entry.title.slice(0, 28)}...` : entry.title)) };
  });
  const total = el("span", { class: "big gold" });
  const answer = el("section", { style: `${at(760, 580, 600)}display:flex;gap:44px` },
    el("div", { style: "display:flex;flex-direction:column;gap:8px;width:200px" }, el("span", { class: "label", style: "color:var(--mid)" }, "MATCHING POINTS"), total,
      el("span", { class: "note" }, `needs ${data.threshold} · runner-up ${data.candidates[1]?.inliers ?? 0}`, el("br"), "SIFT, ratio test, RANSAC")),
    el("div", { style: "display:flex;flex-direction:column;gap:10px;width:350px" }, el("div", { class: "tab-row" }, el("span", { class: "tab" }, data.recognised ? "RECOGNISED" : "NOT IN THE GALLERY")),
      el("span", { style: "font-size:20px;font-weight:300;line-height:1.35" }, data.recognised ? best.title : "No known painting matches"),
      el("span", { class: "note" }, data.recognised ? `${best.artist}${best.year === "unknown" ? "" : `, ${best.year}`}`
        : `The closest one has ${data.candidates[0].inliers} matching points, below the ${data.threshold} needed.`)));
  const heading = el("div", { class: "label", style: at(74, 566) }, "CLOSEST GALLERY PAINTINGS");
  return {
    nodes: [title(6, "RECOGNITION", "06", `the photo compared with all ${number.format(gallery.size)} known paintings`), main.picture, main.frame, painting, frame,
      drawing(...lines.map((line) => line.node)), under("YOUR IMAGE", `${lines.length} OF ${data.candidates[0].inliers} MATCHES DRAWN`), caption, heading, ...cards.map((card) => card.node), answer],
    draw(t) {
      cards.forEach(({ node, count, inliers }, k) => {
        // The cards pass by from the last candidate to the best one.
        const begin = 0.3 + (cards.length - 1 - k) * 0.7;
        const come = between(t, begin, begin + 1.8);
        node.style.opacity = come;
        node.style.transform = `translateX(${(1 - come) * 380}px)`;
        count.textContent = Math.round(inliers * between(t, begin + 0.6, begin + 2.6));
      });
      const come = between(t, 5, 7);
      painting.style.opacity = come;
      painting.style.transform = `translate(${(1 - come) * -300}px, ${(1 - come) * 260}px) scale(${0.3 + 0.7 * come})`;
      frame.style.opacity = caption.style.opacity = between(t, 6.4, 7.4);
      lines.forEach((line, k) => {
        const begin = 6.8 + k * (2.4 / lines.length);
        line.node.setAttribute("opacity", between(t, begin, begin + 0.6));
        line.show(between(t, begin, begin + 1.4));
      });
      total.textContent = Math.round(data.candidates[0].inliers * between(t, 6.4, 9.4));
      answer.children[0].style.opacity = between(t, 6, 7.2);
      answer.children[1].style.opacity = between(t, 9.4, 10.6);
    },
  };
}

// ---------------------------------------------------------------------------
// Step 7: classification
// ---------------------------------------------------------------------------

// Van Gogh in the middle, as on the result screen.
const VOTE_ORDER = ["monet", "van_gogh", "rembrandt"];

function classificationScene({ step, steps, card }) {
  const { data } = step;
  const size = steps[1].data.resized;
  const main = mainPicture(size, [steps[1].urls.resized], "The prepared image");
  const branches = VOTE_ORDER.map((name, k) => {
    const x = 174 + 200 * k;
    const chosen = name === data.label;
    const path = draw("path", { d: k === 1 ? "M 374 496 L 374.01 616" : `M 374 526 Q 374 552 ${k === 0 ? 348 : 400} 552 L ${k === 0 ? 200 : 548} 552 Q ${x} 552 ${x} 578 L ${x} 616`,
      fill: "none", stroke: chosen ? "#E3AE57" : "#EFE4CF", "stroke-opacity": chosen ? 1 : 0.4, "stroke-width": chosen ? 1.6 : 0.9, pathLength: 1, "stroke-dasharray": 1 });
    const circle = draw("circle", { cx: x, cy: 646, r: 30, fill: "rgba(15, 11, 8, 0.8)", stroke: chosen ? "#F0C982" : "rgba(239, 228, 207, 0.6)" });
    const fill = draw("circle", { cx: x, cy: 646, r: 30, fill: "#E3AE57", filter: "url(#glow-strong)" });
    const value = draw("text", { x, y: 651, "text-anchor": "middle", "font-size": 15, "font-weight": 500 });
    return { name, chosen, path, circle, fill, value, node: draw("g", {}, path, circle, chosen ? fill : "", value) };
  });
  const names = el("div", { style: `${at(74, 694, 600)}display:flex;text-align:center;font-size:10px;letter-spacing:0.22em` },
    ...branches.map(({ name, chosen }) => el("span", { style: `width:200px;color:${chosen ? "var(--gold)" : "var(--mid)"}` }, PAINTERS[name].toUpperCase())));

  const bars = VOTE_ORDER.map((name) => {
    const bar = el("div", { style: `height:10px;border-radius:5px;transform-origin:left;width:${100 * data.probabilities[name]}%;background:linear-gradient(90deg,${name === data.label ? "#F0C982,#E3AE57" : "rgba(239,228,207,0.7),rgba(239,228,207,0.35)"})` });
    return { bar, node: el("div", { style: "display:flex;flex-direction:column;gap:9px" },
      el("div", { class: "spread", style: "font-size:12px" }, el("span", {}, PAINTERS[name]), el("span", { class: name === data.label ? "gold" : "" }, percent(data.probabilities[name]))),
      el("div", { style: "height:10px;border-radius:5px;background:rgba(239,228,207,0.08)" }, bar)) };
  });
  const confidence = el("section", { style: `${at(780, 112, 560)}display:flex;flex-direction:column;gap:22px` },
    el("div", { class: "tab-row" }, el("span", { class: "tab" }, "CONFIDENCE PER PAINTER")), ...bars.map((bar) => bar.node));
  const votes = el("section", { style: `${at(780, 344, 560)}display:flex;flex-direction:column;gap:2px` },
    el("div", { class: "tab-row", style: "margin-bottom:8px" }, el("span", { class: "tab" }, "ONE VOTE PER PAIR")),
    ...data.pairs.map(([a, b], k) => el("div", { class: "row" }, el("span", {}, `${PAINTERS[a]} or ${PAINTERS[b]}`.toUpperCase()),
      el("span", {}, `${PAINTERS[data.decisions[k] > 0 ? a : b]} · ${Math.abs(data.decisions[k]).toFixed(2)}`))));
  const verdict = el("section", { style: `${at(780, 520, 560)}display:flex;flex-direction:column;gap:18px` },
    el("span", { style: "font-size:30px;font-weight:300" }, PAINTERS[data.label], data.low_confidence ? el("span", { class: "gold", style: "font-size:14px;margin-left:18px" }, "low confidence") : ""),
    el("div", { style: "display:grid;grid-template-columns:repeat(3,1fr)" },
      ...[["ACCURACY", card.accuracy], ["PRECISION", data.precision], ["RECALL", data.recall]].map(([name, value]) =>
        el("div", { class: "stat" }, el("span", {}, name), el("span", {}, percent(value))))),
    el("span", { class: "note" }, `accuracy over ${card.test_paintings} unseen test paintings; precision and recall for ${PAINTERS[data.label]}`,
      ...(data.low_confidence ? [el("br"), "The votes and the probabilities name different painters, so this painting is close to a boundary."] : [])));
  return {
    nodes: [title(7, "CLASSIFICATION", "07", `support vector machine on all ${featureCount(card)} features`), main.picture, main.frame,
      drawing(...branches.map((branch) => branch.node)), names, confidence, votes, verdict,
      el("div", { class: "note", style: `${at(74, 730, 600)}text-align:center` }, "The model knows only these three painters, so any other painter gets one of their names too.")],
    draw(t) {
      branches.forEach(({ name, chosen, path, circle, fill, value }, k) => {
        path.setAttribute("stroke-dashoffset", 1 - between(t, 0.6, 3));
        circle.setAttribute("opacity", between(t, 2.4, 3.6));
        value.setAttribute("opacity", between(t, 3.4, 4.6));
        value.textContent = Math.round(100 * data.probabilities[name] * between(t, 3.4, 6));
        value.setAttribute("fill", chosen && t > 6.2 ? "#24180A" : "#EFE4CF");
        fill.setAttribute("opacity", between(t, 5.6, 7));
        bars[k].bar.style.transform = `scaleX(${between(t, 3 + k * 0.4, 5.4 + k * 0.4)})`;
      });
      names.style.opacity = between(t, 2.6, 3.8);
      confidence.style.opacity = between(t, 2, 3.2);
      votes.style.opacity = between(t, 4.4, 5.6);
      verdict.style.opacity = between(t, 6, 7.4);
    },
  };
}

// ---------------------------------------------------------------------------
// Step 8: the result screen
// ---------------------------------------------------------------------------

// Short names of the feature groups, for the screen.
const GROUP_NAMES = { "Colour and intensity": "colour", "Texture (LBP, GLCM, Gabor)": "texture", "Edges and strokes (HOG, Harris, strokes)": "edges and strokes" };
const NO_EVIDENCE = "No single measure stands out; the decision comes from many features together.";

// A value or a range of a readable measure. "%" measures are stored as fractions.
function measured(values, { unit, decimals }) {
  const isShare = unit === "%";
  return values.map((value) => (isShare ? 100 * value : value).toFixed(decimals)).join("–") + (isShare ? "%" : "");
}

const measureName = ({ label, unit }) => (unit && unit !== "%" ? `${label}, ${unit}` : label);

// "96%", or "41% → Monet" when the painter changes without this group.
const hiddenText = ({ probability, label }, painter) => `${Math.round(100 * probability)}%${label === painter ? "" : ` → ${PAINTERS[label]}`}`;

// The table on the paper: this painting next to the two most probable painters.
function brushworkTable(painter, { evidence, runner_up: runnerUp }, card) {
  const heading = el("h2", {}, "Brushwork, compared with the training paintings");
  if (evidence.length === 0) {
    return [heading, el("p", {}, NO_EVIDENCE)];
  }
  const head = ["measure", "here", PAINTERS[painter], PAINTERS[runnerUp]].map((text) => el("span", { class: "head" }, text.toUpperCase()));
  const rows = evidence.flatMap((item) => [el("span", {}, measureName(item)), el("b", {}, measured([item.value], item)),
    el("span", {}, measured(item.predicted_range, item)), el("span", { class: "other" }, measured(item.runner_up_range, item))]);
  return [heading, el("div", { class: "measures" }, ...head, ...rows),
    el("i", { class: "small" }, `typical = middle 80% of the ${card.profiles.paintings} training paintings`)];
}

function paper(name, label, count, ...content) {
  return el("section", { class: "entry", "aria-label": name }, el("img", { src: "assets/paper.jpg", alt: "" }),
    el("div", {}, el("div", { class: "paper-label" }, el("span", {}, `06 · ${label}`), el("span", {}, count)), ...content));
}

function galleryEntry(painting, recognition, count, brushwork) {
  // The source also says in brackets which parts of the metadata were used.
  const facts = [["Painter:", el("b", {}, painting.artist)], ["Year:", painting.year], ["Style:", painting.style], ["Source:", painting.source.split(" (")[0]]];
  // Longer titles are set smaller, so that everything fits on the paper.
  const size = painting.title.length > 29 ? "longest" : painting.title.length > 21 ? "long" : "";
  return paper("Gallery entry", "RECOGNISED IN THE GALLERY", count,
    el("h1", { class: size }, painting.title), el("div", { class: "rule" }),
    el("div", { class: "facts" }, ...facts.flatMap(([name, value]) => [el("span", {}, name), el("span", {}, value)])),
    ...(size === "" ? [el("h2", {}, "Overview"), el("p", {}, painting.description)] : [el("p", { class: "apart" }, el("b", {}, "Overview:"), ` ${painting.description}`)]),
    el("p", { class: "apart" }, el("b", {}, "Decision:"), ` recognised, ${number.format(recognition.candidates[0].inliers)} matching points (needs ${recognition.threshold}).`),
    ...brushwork);
}

function unknownEntry(closest, recognition, count, painter, brushwork) {
  return paper("Not in the gallery", "NOT IN THE GALLERY", count,
    el("h1", {}, "Unknown painting"), el("div", { class: "rule" }),
    el("p", {}, `None of the ${count} known paintings matches this image.`),
    el("p", { class: "apart" }, el("b", {}, "Closest candidate:"), ` ${describe(closest)}`),
    el("p", { class: "apart" }, el("b", {}, "Decision:"), ` rejected, ${recognition.candidates[0].inliers} matching points (needs ${recognition.threshold}).`),
    el("p", { class: "apart" }, el("b", {}, "Painter:"), painter ? ` the brushwork is closest to ${PAINTERS[painter]}, among the three painters the model knows.` : " not analysed, the image is too small."),
    ...brushwork);
}

// Three numbers about this painting, and what happens without each group of features.
// isClosest: the painting is by someone else, so the painter is only the closest one.
function whyPainter(painter, explanation, card, isClosest) {
  const { confidence, runner_up: runnerUp, lead, hidden, outside, typical_outside: typical } = explanation;
  const name = PAINTERS[painter];
  const heading = isClosest ? `CLOSEST OF THREE · ${name.toUpperCase()}` : `WHY ${name.toUpperCase()} · THIS PAINTING`;
  // The votes can name a painter who is not the most probable one.
  const distance = lead < 0 ? ["BEHIND", String(-lead)] : ["AHEAD OF", `+${lead}`];
  const stats = [["CONFIDENCE", `${Math.round(100 * confidence)}%`, `${name} probability`],
    [`${distance[0]} ${PAINTERS[runnerUp].toUpperCase()}`, distance[1], "points, runner-up"],
    ["UNLIKE TRAINING", outside.length, `of ${featureCount(card)} · typical ${typical}`]];
  return el("section", { style: `${at(880, 588, 480)}display:flex;flex-direction:column;gap:14px`, "aria-label": heading },
    el("div", { class: "tab-row" }, el("span", { class: "tab", style: "padding-right:80px" }, heading)),
    el("div", { style: "display:grid;grid-template-columns:repeat(3,minmax(0,1fr))" }, ...stats.map(([title, value, below], k) =>
      el("div", { class: "stat" }, el("span", {}, title), el("span", k === 0 ? { class: "gold" } : {}, value), el("i", {}, below)))),
    el("div", { style: "display:flex;flex-direction:column;gap:6px" },
      el("span", { class: "label", style: "letter-spacing:0.22em;color:var(--mid);white-space:nowrap" }, `${name.toUpperCase()} % IF ONE GROUP IS SET TO THE TRAINING AVERAGE`),
      el("div", { style: "display:flex;flex-wrap:wrap;gap:4px 22px" }, ...Object.entries(hidden).map(([group, change]) =>
        el("span", {}, el("i", { style: "color:var(--mid)" }, GROUP_NAMES[group]), ` ${hiddenText(change, painter)}`)))));
}

export function resultScene({ steps, gallery, card, onAgain, onReplay, onEveryStep }) {
  const recognition = steps[6].data;
  const result = steps[8].data;
  const count = number.format(gallery.size);
  const best = gallery.get(recognition.candidates[0].painting_id);
  const photo = steps[6].urls.photo;

  // The matched painting is the large picture; without a match, the photo is.
  const big = fit(recognition.recognised ? best.size : recognition.photo_size, { left: 330, top: 340, width: 480, height: 300 });
  const small = fit(recognition.photo_size, { left: 330, top: 110, width: 280, height: 175 });
  const hero = el("div", { class: "painting", style: boxStyle(big) }, el("img", { src: recognition.recognised ? imageAddress(best.id) : photo, alt: recognition.recognised ? describe(best) : "Your image" }));
  const nodes = [el("div", { class: "breathe", style: `position:absolute;${boxStyle(big)}box-shadow:0 0 40px 4px rgba(236,180,96,0.4),0 0 150px 30px rgba(236,180,96,0.16)` }), hero];
  const shapes = [brackets(grow(big, 10), 16, { "stroke-opacity": 0.6 }), ringNode(570, 316, 8)];
  let lines = [];
  if (recognition.recognised) {
    nodes.push(el("div", { class: "painting", style: `${boxStyle(small)}box-shadow:0 18px 36px rgba(0,0,0,0.55)` }, el("img", { src: photo, alt: "Your image" })),
      el("i", { style: `${at(330, 82)}font-size:11px;color:var(--mid)` }, "your image"));
    shapes.push(brackets(grow(small, 6), 10, { "stroke-opacity": 0.4 }));
    lines = matchLines(recognition.pairs, small, recognition.photo_size, big, best.size);
  }

  const points = el("section", { style: `${at(640, 112, 210)}display:flex;flex-direction:column;gap:6px` },
    el("span", { class: "label", style: "color:var(--mid)" }, "MATCHING POINTS"), el("span", { class: "big gold" }, number.format(recognition.candidates[0].inliers)),
    el("span", { class: "note" }, `needs ${recognition.threshold} · runner-up ${recognition.candidates[1]?.inliers ?? 0}`, el("br"), "SIFT, ratio test, RANSAC"));
  const candidates = el("section", { style: `${at(74, 104, 200)}display:flex;flex-direction:column;gap:22px` }, el("span", { class: "label" }, "GALLERY CANDIDATES"),
    ...recognition.candidates.map(({ painting_id: id, inliers }, k) => {
      const isBest = k === 0 && recognition.recognised;
      return el("div", { class: `candidate${isBest ? " best" : ""}`, style: "display:flex;gap:16px;align-items:flex-end" },
        el("img", { src: imageAddress(id), alt: describe(gallery.get(id)), title: describe(gallery.get(id)), style: `width:54px;height:70px;opacity:${isBest ? 1 : 0.72}` }),
        el("div", { style: "display:flex;flex-direction:column;gap:3px" }, el("span", { class: "label" }, isBest ? "01 · BEST" : two(k + 1)),
          el("span", { style: `font-size:20px;font-weight:300;line-height:1;color:${isBest ? "var(--gold)" : "var(--cream)"}` }, number.format(inliers))));
    }),
    el("span", { class: "note", style: "color:var(--dim)" }, `searched against all ${count} paintings`));

  // The painter, or why there is none.
  const painterText = el("span", { style: "color:var(--dim)" });
  // Below it: whether the classifier was trained with this painting or does
  // not know its painter, and a file the JPEG decoder did not read.
  const notes = el("div", { class: "note", style: `${at(330, 790, 480)}display:flex;flex-direction:column;gap:5px;text-align:center` },
    painterText, el("span", {}, result.split_note ?? result.outside_note ?? ""),
    el("span", { style: "font-size:10px;color:var(--dim)" }, decoderNote(steps[0].data)));
  if (result.painter) {
    const { probabilities } = steps[7].data;
    VOTE_ORDER.forEach((name, k) => {
      const x = 410 + 160 * k;
      const chosen = name === result.painter;
      shapes.push(draw("path", { d: k === 1 ? "M 570 652 L 570.01 720" : `M 570 652 L 570 680 Q 570 696 ${k === 0 ? 554 : 586} 696 L ${k === 0 ? 426 : 714} 696 Q ${x} 696 ${x} 712 L ${x} 720`, fill: "none", stroke: chosen ? "#E3AE57" : "#EFE4CF", "stroke-opacity": chosen ? 1 : 0.4, "stroke-width": chosen ? 1.4 : 0.9 }),
        draw("circle", { cx: x, cy: 738, r: 17, fill: chosen ? "#E3AE57" : "rgba(15, 11, 8, 0.8)", stroke: chosen ? "#F0C982" : "rgba(239, 228, 207, 0.6)", ...(chosen ? { filter: "url(#glow-strong)" } : {}) }),
        draw("text", { x, y: 742, "text-anchor": "middle", "font-size": 11, "font-weight": 500, fill: chosen ? "#24180A" : "#EFE4CF" }, Math.round(100 * probabilities[name])));
    });
    nodes.push(el("section", { "aria-label": "Whose brushwork", style: `${at(330, 766, 480)}display:flex;text-align:center;font-size:9px;letter-spacing:0.22em` },
      ...VOTE_ORDER.map((name) => el("span", { style: `width:160px;color:${name === result.painter ? "var(--gold)" : "var(--mid)"}` }, PAINTERS[name].toUpperCase()))));
    painterText.textContent = `brushwork closest to ${PAINTERS[result.painter]} · confidence in %${result.low_confidence ? " · low confidence: the votes and the probabilities disagree" : ""}`;
  } else {
    const intake = steps[0].data;
    notes.style.top = "700px";
    painterText.textContent = `The painter analysis needs a larger image: the shorter side must have at least ${number.format(card.smallest_short_side)} px, and this one has ${number.format(intake.short_side)}.`;
  }

  // A photo too small for the painter analysis has no explanation.
  const explanation = steps[7]?.data.explanation;
  const brushwork = explanation ? brushworkTable(result.painter, explanation, card) : [];
  const entry = recognition.recognised ? galleryEntry(best, recognition, count, brushwork) : unknownEntry(best, recognition, count, result.painter, brushwork);
  const why = explanation ? whyPainter(result.painter, explanation, card, result.outside_note !== null) : el("section");
  const button = (text, kind, action) => {
    const node = el("button", { type: "button", class: kind }, text);
    node.addEventListener("click", action);
    return node;
  };
  const buttons = el("div", { class: "buttons" }, button("ANALYSE ANOTHER", "main", onAgain), button("REPLAY", "quiet", onReplay), button("EVERY STEP", "quiet", onEveryStep));
  const parts = [candidates, points, notes];
  return {
    nodes: [...nodes, drawing(...shapes, ...lines.map((line) => line.node)), ...parts, entry, why, buttons],
    draw(t) {
      const rise = between(t, 0.6, 3);
      hero.style.opacity = between(t, 0, 1.6);
      // The paper unfolds from its upper edge.
      entry.style.opacity = between(t, 0.6, 2);
      entry.style.transformOrigin = "top";
      entry.style.transform = `perspective(1200px) rotateX(${(1 - rise) * -70}deg)`;
      lines.forEach((line, k) => { line.show(between(t, 1.4 + k * 0.03, 3 + k * 0.03)); });
      for (const part of parts) {
        part.style.opacity = between(t, 1, 2.4);
      }
      why.style.opacity = between(t, 3, 4.6);
      buttons.style.opacity = between(t, 4.4, 5.6);
    },
  };
}

export const SCENES = [intakeScene, preprocessingScene, patchesScene, claheScene, segmentationScene, featuresScene, recognitionScene, classificationScene];

// ---------------------------------------------------------------------------
// Every step: images and numbers without motion
// ---------------------------------------------------------------------------

// The numbers of the "why" block and of the table on the paper.
function explanationFacts(painter, { runner_up: runnerUp, lead, hidden, outside, typical_outside: typical, evidence }) {
  return [[`lead over ${PAINTERS[runnerUp]}`, `${lead} points`],
    ...Object.entries(hidden).map(([group, change]) => [`${GROUP_NAMES[group]} set to the training average`, hiddenText(change, painter)]),
    ["features outside the training range", `${outside.length} (typical ${typical})${outside.length > 0 ? `: ${outside.join(", ")}` : ""}`],
    ...(evidence.length === 0 ? [["measures that stand out", "none"]] : evidence.map((item) => [measureName(item),
      `${measured([item.value], item)} (${PAINTERS[painter]} ${measured(item.predicted_range, item)}, ${PAINTERS[runnerUp]} ${measured(item.runner_up_range, item)})`]))];
}

export function stillSteps({ steps, gallery, card }) {
  const size = ([width, height]) => `${number.format(width)} × ${number.format(height)} px`;
  const lists = {
    0: ({ data }) => [["file", data.file_name], ["size", `${(data.bytes / 1e6).toFixed(2)} MB`], ["pixels", size([data.width, data.height])],
      ["shorter side", `${number.format(data.short_side)} px`], ["read with", readWith(data)], ["painter analysis", data.painter_possible ? "possible" : "needs a larger image"]],
    1: ({ data }) => [["original", size(data.before)], ["border removed", `${data.border_percent}% on every side`], ["after the crop", size(data.cropped)], ["resized", size(data.resized)]],
    2: ({ data }) => [["patches", `${data.accepted.length} of ${data.patch_size} px`], ["candidates drawn", data.accepted.length + data.rejected.length],
      ["rejected, flat", data.rejected.filter((c) => c.reason === "flat").length], ["rejected, overlap", data.rejected.filter((c) => c.reason === "overlap").length],
      ["smallest mean gradient allowed", data.min_gradient], ["largest overlap allowed", `${100 * data.max_overlap}%`],
      ["mean gradients kept", data.accepted.map((c) => c.texture.toFixed(1)).join(", ")]],
    3: ({ data }) => [["tiles", `${data.tiles} × ${data.tiles}`], ["clip limit", data.clip_limit], ["contrast (std) before", data.std_before.toFixed(1)], ["contrast (std) after", data.std_after.toFixed(1)]],
    4: ({ data }) => [["strokes", number.format(data.patches.reduce((sum, p) => sum + p.strokes, 0))], ["strokes per patch", data.patches.map((p) => p.strokes).join(", ")],
      ["Canny low / high", data.patches.map((p) => `${p.low}/${p.high}`).join(", ")], ["stroke area kept", `${data.min_area} to ${number.format(data.max_area)} px`],
      ["directions, 22.5° bins", data.directions.map((share) => percent(share)).join(", ")]],
    5: ({ data }) => data.features.map((feature) => [feature.name, shortValue(feature.value)]),
    6: ({ data }) => [["decision", data.recognised ? "recognised" : "unknown painting"], ["matching points needed", data.threshold],
      ...data.candidates.map(({ painting_id: id, inliers }, k) => [`candidate ${k + 1}`, `${describe(gallery.get(id))}: ${inliers}`])],
    7: ({ data }) => [["painter", `${PAINTERS[data.label]}${data.low_confidence ? " (low confidence)" : ""}`], ...VOTE_ORDER.map((name) => [`probability, ${PAINTERS[name]}`, percent(data.probabilities[name])]),
      ...data.pairs.map(([a, b], k) => [`${PAINTERS[a]} or ${PAINTERS[b]}`, data.decisions[k].toFixed(3)]), ["precision for this painter", percent(data.precision)], ["recall for this painter", percent(data.recall)],
      ...explanationFacts(data.label, data.explanation)],
    8: ({ data }) => [["painting", data.painting_id === "unknown" ? "unknown" : describe(gallery.get(data.painting_id))], ["painter by brushwork", data.painter ? PAINTERS[data.painter] : "not analysed"], ...(data.split_note ? [["dataset split", data.split_note]] : []), ...(data.outside_note ? [["note", data.outside_note]] : []), ["test accuracy of the model", percent(card.accuracy)]],
  };
  return Object.values(steps).map((step) => {
    const pictures = Object.entries(step.urls).map(([name, src]) => {
      const small = step.step === 4;
      return el("figure", small ? { class: "small" } : {}, el("img", { src, alt: name, loading: "lazy" }), el("figcaption", {}, name.replace(/_(\d+)$/, (_, k) => ` ${two(Number(k) + 1)}`)));
    });
    if (step.step === 6) {
      const best = gallery.get(step.data.candidates[0].painting_id);
      pictures.push(el("figure", {}, el("img", { src: imageAddress(best.id), alt: describe(best) }), el("figcaption", {}, "best candidate")));
    }
    const facts = lists[step.step](step);
    return el("section", { class: "still" }, el("h3", {}, `${two(step.step)} · ${step.name.toUpperCase()}`, el("i", {}, `computed in ${step.seconds.toFixed(2)} s`)),
      el("div", { class: "pictures" }, ...pictures),
      el("dl", step.step === 5 ? { class: "features" } : {}, ...facts.flatMap(([name, value]) => [el("dt", {}, name), el("dd", {}, String(value))])));
  });
}
