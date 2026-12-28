// Check that the web console gives the same answers as the saved results.
//
// It runs the built site's own files (brushprint.zip, the model, the gallery
// and the JPEG decoder) under the same Pyodide release as the browser, on all
// the test paintings and all the test photos of the recognition, and compares
// the answers with results/. Run from the project folder with:
//     npm install --prefix <some folder> pyodide@314.0.8
//     .venv/bin/python scripts/build_web.py
//     node scripts/check_web.mjs <some folder> painter [processes]
//     node scripts/check_web.mjs <some folder> recognition [processes]
// The answers are written to output/web_check/. The Python part is in
// scripts/check_web.py. It needs the local dataset, so it does not run on GitHub.

import { fork } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { PAINTER_PACKAGES, PYODIDE_VERSION } from "../web/config.js";

const PROJECT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const SITE = path.join(PROJECT, "output", "site");
const DECODER = path.join(SITE, "vendor", "jsquash-jpeg");

const [folder, check, processes = "6", part] = process.argv.slice(2);
if (!folder || !["painter", "recognition"].includes(check)) {
  console.error("usage: node scripts/check_web.mjs <folder with pyodide> painter|recognition [processes]");
  process.exit(1);
}

// The JPEG decoder of the site, as a function from a file path to [pixels, width, height].
async function loadDecoder() {
  const { default: decode, init } = await import(pathToFileURL(path.join(DECODER, "decode.js")));
  await init(await WebAssembly.compile(fs.readFileSync(path.join(DECODER, "codec", "dec", "mozjpeg_dec.wasm"))));
  return async (file) => {
    const image = await decode(fs.readFileSync(file.replace("/project", PROJECT)));
    return [image.data, image.width, image.height];
  };
}

async function runPython(call) {
  const packageDir = path.resolve(folder, "node_modules", "pyodide");
  const { loadPyodide, version } = await import(pathToFileURL(path.join(packageDir, "pyodide.mjs")));
  if (version !== PYODIDE_VERSION) {
    throw new Error(`Pyodide ${version} found, but the site uses ${PYODIDE_VERSION}`);
  }
  const pyodide = await loadPyodide({ packageCacheDir: path.resolve(folder, "packages") });
  await pyodide.loadPackage(PAINTER_PACKAGES, { messageCallback: () => {} });
  pyodide.FS.mkdirTree("/project");
  pyodide.FS.mount(pyodide.FS.filesystems.NODEFS, { root: PROJECT }, "/project");
  // Pyodide takes plain byte arrays, not Node's Buffer.
  const zip = new Uint8Array(fs.readFileSync(path.join(SITE, "brushprint.zip")));
  pyodide.unpackArchive(zip, "zip", { extractDir: "/site" });
  pyodide.registerJsModule("decoder", { decode: await loadDecoder() });
  await pyodide.runPythonAsync(fs.readFileSync(path.join(PROJECT, "scripts", "check_web.py"), "utf8"));
  await pyodide.runPythonAsync(call);
}

if (part !== undefined) {
  // One of the parallel processes: a share of the images.
  await runPython(`await ${check}_part(${part}, ${processes})`);
} else {
  fs.mkdirSync(path.join(PROJECT, "output", "web_check"), { recursive: true });
  const children = [];
  for (let number = 0; number < Number(processes); number++) {
    const child = fork(fileURLToPath(import.meta.url), [folder, check, processes, String(number)]);
    children.push(new Promise((resolve) => child.on("exit", resolve)));
  }
  const codes = await Promise.all(children);
  if (codes.some((code) => code !== 0)) {
    throw new Error("a process failed, so nothing was compared");
  }
  await runPython(`compare_${check}(${processes})`);
}
