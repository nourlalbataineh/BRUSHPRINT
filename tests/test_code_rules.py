"""Course rule: images are shown with matplotlib only, never with OpenCV windows.

The source code is parsed with Python's ast module rather than searched as
text, so a comment or string that mentions cv2.imshow is not a violation,
while an aliased import such as "import cv2 as cv" is still caught.
"""

import ast
import re

from brushprint.config import PROJECT_DIR

WINDOW_FUNCTIONS = {"imshow", "namedWindow", "waitKey", "destroyAllWindows", "destroyWindow"}
FOLDERS_TO_SCAN = ["brushprint", "scripts", "tests"]


def find_cv2_names(tree):
    """Return (names bound to the cv2 module, names bound to a cv2 window function)."""
    module_names = {"cv2"}
    function_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "cv2":
                    # "import cv2 as cv" binds the module to the name "cv".
                    module_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "cv2":
            for alias in node.names:
                if alias.name in WINDOW_FUNCTIONS:
                    function_names.add(alias.asname or alias.name)
    return module_names, function_names


def find_window_function_uses(source, file_label):
    """Return one "file:line: text" message per OpenCV window function used."""
    tree = ast.parse(source)
    module_names, function_names = find_cv2_names(tree)

    problems = []
    for node in ast.walk(tree):
        # "from cv2 import imshow" is reported even if the name is never called.
        if isinstance(node, ast.ImportFrom) and node.module == "cv2":
            for alias in node.names:
                if alias.name in WINDOW_FUNCTIONS:
                    problems.append(f"{file_label}:{node.lineno}: from cv2 import {alias.name}")

        # cv2.imshow or cv.imshow, whether it is called or stored in a variable.
        # plt.imshow and axis.imshow pass because plt and axis are not cv2.
        elif isinstance(node, ast.Attribute) and node.attr in WINDOW_FUNCTIONS:
            if isinstance(node.value, ast.Name) and node.value.id in module_names:
                problems.append(f"{file_label}:{node.lineno}: {node.value.id}.{node.attr}")

        # A call through a name imported with "from cv2 import ...".
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in function_names:
                problems.append(f"{file_label}:{node.lineno}: {node.func.id}(...)")

    return sorted(problems)


def python_files_to_scan():
    files = []
    for folder in FOLDERS_TO_SCAN:
        files.extend(sorted((PROJECT_DIR / folder).rglob("*.py")))
    return files


def test_no_opencv_window_functions_in_the_code():
    files = python_files_to_scan()
    # Guards the test itself: an empty scan would pass without checking anything.
    assert len(files) > 0

    problems = []
    for path in files:
        label = str(path.relative_to(PROJECT_DIR))
        problems.extend(find_window_function_uses(path.read_text(encoding="utf-8"), label))

    assert problems == [], "OpenCV window functions are not allowed; use matplotlib:\n" + "\n".join(problems)


def find_window_names_in_text(text, file_label):
    """Return one message per line of a web file that uses an OpenCV window function."""
    # The web files hold Python inside JavaScript strings, so they are searched
    # as text; the name must follow "cv2." or "cv.".
    pattern = re.compile(r"\bcv2?\.(" + "|".join(sorted(WINDOW_FUNCTIONS)) + r")\b")
    problems = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        for match in pattern.finditer(line):
            problems.append(f"{file_label}:{line_number}: {match.group(0)}")
    return problems


def test_no_opencv_window_functions_in_the_web_console():
    files = [path for path in sorted((PROJECT_DIR / "web").rglob("*")) if path.suffix in {".js", ".html", ".css"}]
    files.append(PROJECT_DIR / "scripts" / "check_web.mjs")
    assert len(files) > 1

    problems = []
    for path in files:
        label = str(path.relative_to(PROJECT_DIR))
        problems.extend(find_window_names_in_text(path.read_text(encoding="utf-8"), label))
    assert problems == []


# =============================================================================
# SELF-CHECKS: the scanner must catch every form and allow matplotlib
# =============================================================================

def test_scanner_flags_cv2_imshow():
    source = "import cv2\nimage = cv2.imread('a.jpg')\ncv2.imshow('window', image)\n"
    assert find_window_function_uses(source, "example.py") == ["example.py:3: cv2.imshow"]


def test_scanner_flags_every_window_function():
    source = "\n".join(f"cv2.{name}()" for name in sorted(WINDOW_FUNCTIONS))
    assert len(find_window_function_uses(source, "example.py")) == len(WINDOW_FUNCTIONS)


def test_scanner_flags_an_aliased_module():
    source = "import cv2 as cv\ncv.waitKey(0)\n"
    assert find_window_function_uses(source, "example.py") == ["example.py:2: cv.waitKey"]


def test_scanner_flags_from_import_and_its_call():
    source = "from cv2 import destroyAllWindows as close_all\nclose_all()\n"
    assert find_window_function_uses(source, "example.py") == [
        "example.py:1: from cv2 import destroyAllWindows",
        "example.py:2: close_all(...)",
    ]


def test_scanner_flags_a_stored_reference():
    source = "import cv2\nshow = cv2.imshow\n"
    assert find_window_function_uses(source, "example.py") == ["example.py:2: cv2.imshow"]


def test_scanner_allows_matplotlib_imshow():
    source = (
        "import cv2\n"
        "import matplotlib.pyplot as plt\n"
        "image = cv2.cvtColor(cv2.imread('a.jpg'), cv2.COLOR_BGR2RGB)\n"
        "plt.imshow(image)\n"
        "figure, axis = plt.subplots()\n"
        "axis.imshow(image, cmap='gray', vmin=0, vmax=255)\n"
    )
    assert find_window_function_uses(source, "example.py") == []


def test_scanner_ignores_comments_and_strings():
    source = "# never call cv2.imshow\nnote = 'cv2.imshow is not allowed'\n"
    assert find_window_function_uses(source, "example.py") == []


def test_text_scanner_finds_python_inside_javascript():
    text = "const code = `\nimport cv2\ncv2.imshow('window', image)\n`;\nplt.imshow(image);\n"
    assert find_window_names_in_text(text, "example.js") == ["example.js:3: cv2.imshow"]
