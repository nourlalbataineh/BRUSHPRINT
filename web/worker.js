// A worker loads Python (Pyodide) with the brushprint package and runs it away
// from the page, so the animation never waits for a computation.
//
// There are two kinds, chosen by the "start" message:
// - "painter": decodes the photo and runs steps 0-5 and 7, and puts the
//   results of the search together into steps 6 and 8;
// - "search": compares the photo with its share of the gallery.
//
// Every message from the page has an "analysis" number, which is sent back
// with the answer, so the page can ignore answers about an earlier photo.

import { PAINTER_PACKAGES, PYODIDE_URL, SEARCH_PACKAGES } from "./config.js";
import decodeJpeg, { init as initDecoder } from "./vendor/jsquash-jpeg/decode.js";

// Small Python helpers between the messages and brushprint.
const PAINTER_PYTHON = `
import io, json
import numpy as np
from brushprint import web

model = web.load_web_model(io.BytesIO(open("/data/model.npz", "rb").read()))
card = json.loads(open("/data/model_card.json").read())
listing = json.loads(open("/data/gallery.json").read())
splits = {painting["id"]: painting["split"] for painting in listing["paintings"]}
steps_done = {}

def start(data, file_name, pixels, width, height):
    global photo
    photo = data.to_bytes()
    steps_done.clear()
    rgb = None
    if pixels is not None:
        # The decoder returns four channels; the last one is empty.
        rgba = np.frombuffer(pixels.to_bytes(), dtype=np.uint8).reshape(height, width, 4)
        rgb = rgba[:, :, :3].copy()
    for step in web.painter_steps(photo, file_name, model, card, rgb):
        steps_done[step["step"]] = step
        yield step

def finish(parts, seconds):
    import time
    step = web.recognition_step(photo, json.loads(parts), time.time() - seconds)
    steps_done[6] = step
    return [step, web.result_step(steps_done, splits)]
`;

const SEARCH_PYTHON = `
import json
from brushprint import gallery_search

gallery = {}

def add_file(data, paintings):
    data = data.to_bytes()
    for painting in json.loads(paintings):
        gallery[painting["id"]] = gallery_search.unpack_features(data, painting["offset"], painting["points"])

def search(data):
    query = gallery_search.photo_features(data.to_bytes())
    scores = []
    for batch in gallery_search.match_batches(query, gallery):
        scores.extend(batch)
        yield len(batch)
    yield json.dumps(gallery_search.finish_search(query, gallery, scores))
`;

let pyodide;
let decoder;  // the compiled JPEG decoder

function report(text) {
  self.postMessage({ type: "progress", text });
}

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`cannot load ${url} (${response.status})`);
  }
  return new Uint8Array(await response.arrayBuffer());
}

async function startPython(packages) {
  const { loadPyodide } = await import(`${PYODIDE_URL}pyodide.mjs`);
  pyodide = await loadPyodide({ indexURL: PYODIDE_URL });
  report("python ready, loading the vision libraries");
  await pyodide.loadPackage(packages, { messageCallback: () => {} });
  pyodide.unpackArchive(await download("brushprint.zip"), "zip", { extractDir: "/site" });
  pyodide.runPython('import sys; sys.path.insert(0, "/site")');
  pyodide.FS.mkdirTree("/data");
}

async function startPainter() {
  report("loading python");
  await startPython(PAINTER_PACKAGES);
  for (const name of ["model.npz", "model_card.json", "gallery.json"]) {
    pyodide.FS.writeFile(`/data/${name}`, await download(`data/${name}`));
  }
  pyodide.runPython(PAINTER_PYTHON);
  const wasm = await download("vendor/jsquash-jpeg/codec/dec/mozjpeg_dec.wasm");
  decoder = await WebAssembly.compile(wasm);
}

async function startSearch(files) {
  await startPython(SEARCH_PACKAGES);
  pyodide.runPython(SEARCH_PYTHON);
  const { paintings } = await (await fetch("data/gallery.json")).json();
  for (const number of files) {
    const data = await download(`data/gallery-${String(number).padStart(2, "0")}.bin`);
    const inFile = paintings.filter((painting) => painting.file === number);
    pyodide.globals.get("add_file")(data, JSON.stringify(inFile));
    self.postMessage({ type: "gallery-file" });
  }
}

// The pixels of a JPEG, decoded with the same library as the project's
// results, or null: Pillow then reads the file inside Python.
async function decode(bytes) {
  const isJpeg = bytes[0] === 0xff && bytes[1] === 0xd8;
  if (!isJpeg) {
    return null;
  }
  try {
    // A file the decoder refuses leaves it unusable, so each photo gets a new one.
    await initDecoder(decoder);
    return await decodeJpeg(bytes);
  } catch (error) {
    // For example a CMYK JPEG.
    console.warn("JPEG decoder:", error);
    return null;
  }
}

// A Python step as a plain object; its images become byte arrays.
function toMessage(step) {
  const plain = step.toJs({ dict_converter: Object.fromEntries });
  step.destroy();
  return plain;
}

async function analyse({ analysis, data, fileName }) {
  const bytes = new Uint8Array(data);
  const image = await decode(bytes);
  const pixels = image ? new Uint8Array(image.data.buffer) : undefined;
  const steps = pyodide.globals.get("start")(bytes, fileName, pixels, image?.width, image?.height);
  for (const step of steps) {
    self.postMessage({ type: "step", analysis, step: toMessage(step) });
  }
  self.postMessage({ type: "painter-done", analysis });
}

function finish({ analysis, parts, seconds }) {
  const steps = pyodide.globals.get("finish")(JSON.stringify(parts), seconds);
  for (const step of steps) {
    self.postMessage({ type: "step", analysis, step: toMessage(step) });
  }
}

function search({ analysis, data }) {
  for (const answer of pyodide.globals.get("search")(new Uint8Array(data))) {
    // A number while the search runs, then the candidates as JSON.
    if (typeof answer === "number") {
      self.postMessage({ type: "searched", analysis, added: answer });
    } else {
      self.postMessage({ type: "part", analysis, part: JSON.parse(answer) });
    }
  }
}

// The last line of a Python error is its message; the rest is the traceback.
function shortMessage(error) {
  const lines = String(error.message ?? error).trim().split("\n");
  return lines[lines.length - 1];
}

self.onmessage = async ({ data: message }) => {
  try {
    if (message.type === "start") {
      await (message.kind === "painter" ? startPainter() : startSearch(message.files));
      self.postMessage({ type: "ready" });
    } else if (message.type === "analyse") {
      await analyse(message);
    } else if (message.type === "finish") {
      finish(message);
    } else if (message.type === "search") {
      search(message);
    }
  } catch (error) {
    console.error(error);
    self.postMessage({ type: "error", analysis: message.analysis, text: shortMessage(error) });
  }
};
