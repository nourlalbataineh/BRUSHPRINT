// The page: loads the workers, takes a photo, sends it to them and plays the
// nine steps with their results. The scenes themselves are in scenes.js.

import { MAX_FILE_BYTES, SEARCH_WORKERS, STEP_SECONDS } from "./config.js";
import { SCENES, el, imageAddress, resultScene, stillSteps } from "./scenes.js";

const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("en-US");
const two = (value) => String(value).padStart(2, "0");
const calm = window.matchMedia("(prefers-reduced-motion: reduce)");

const STEP_LABELS = ["Intake", "Preprocessing", "Patches", "Filtering · CLAHE", "Segmentation", "Features", "Recognition", "Classification", "Result"];
const RAIL = ["INTAKE", "PREPROCESS", "PATCHES", "CLAHE", "SEGMENT", "FEATURES", "RECOGNISE", "CLASSIFY"];
const RESULT_STEP = 8;
const FADE_SECONDS = 1;      // from one scene to the next
const FAST = 4;              // speed while the right arrow is held
const HOLD_MILLISECONDS = 300;
const PAINTER_INDEX = [
  ["van_gogh", "VAN GOGH", "vincent-van-gogh_self-portrait-1887"],
  ["monet", "MONET", "claude-monet_water-lilies-1917-3"],
  ["rembrandt", "REMBRANDT", "rembrandt_large-self-portrait-1652"],
  ["leonardo", "LEONARDO", "leonardo-da-vinci_mona-lisa"],
];

let gallery;        // Map from painting id to its entry in gallery.json
let card;           // model_card.json
let galleryFiles;   // number of files the gallery is stored in
let painter;        // the worker for steps 0-5 and 7
let searchers = []; // the workers for step 6
let screen = "rest";
let analysis = null; // the photo being analysed, see newAnalysis

// ---------------------------------------------------------------------------
// The canvas and the frame around the screens
// ---------------------------------------------------------------------------

// The canvas keeps its shape: it is scaled to the window and centred in it.
function scaleCanvas() {
  const width = Math.min(window.innerWidth, 1920);
  const scale = Math.min(width / 1440, window.innerHeight / 900);
  byId("canvas").style.transform = `scale(${scale}) translate(-50%, -50%)`;
}

function showScreen(name) {
  screen = name;
  for (const id of ["rest", "analysis", "result"]) {
    byId(id).classList.toggle("active", id === name);
    // Hidden screens cannot be reached with the keyboard.
    byId(id).inert = id !== name;
  }
}

// Mark the current step on the left edge; 8 marks every step as done.
function markRail(step) {
  [...byId("rail").children].forEach((label, k) => {
    label.className = k < step ? "done" : (k === step ? "now" : "");
  });
  const label = byId("rail").children[Math.min(step, RAIL.length - 1)];
  const middle = 96 + label.offsetTop + label.offsetHeight / 2;
  byId("rail-mark").style.transform = `translateY(${middle - 37}px)`;
}

function setStatus(...parts) {
  byId("status").replaceChildren(...parts.map((part) => (typeof part === "string" ? el("span", {}, part) : part)));
}

function restStatus(word) {
  setStatus("SV.RBF · SIFT.1000", el("span", {}, "STATUS ", el("span", { class: "bright" }, word)));
}

function log(status, prompt, isProblem = false) {
  byId("log").classList.toggle("problem", isProblem);
  byId("log-status").textContent = `> ${status}`;
  byId("log-prompt").textContent = prompt;
}

// ---------------------------------------------------------------------------
// The rest screen
// ---------------------------------------------------------------------------

function fillRestScreen() {
  const paintings = [...gallery.values()];
  const count = number.format(paintings.length);
  byId("gallery-count").textContent = count;
  byId("tiles-count").textContent = `‹ ${count} ›`;
  byId("smallest-side").textContent = number.format(card.smallest_short_side);

  for (const [name, label, id] of PAINTER_INDEX) {
    const size = paintings.filter((painting) => painting.class === name).length;
    const text = name === "leonardo" ? `gallery only · ${size}` : `${size} paintings`;
    byId("painters").append(el("div", { class: "painter", style: name === "leonardo" ? "opacity:0.75" : "" },
      el("img", { src: imageAddress(id), alt: gallery.get(id).title }), el("div", {}, el("b", {}, label), el("i", {}, text))));
  }
  for (let k = 0; k < 15; k++) {
    const painting = paintings[Math.floor((k + 0.5) * paintings.length / 15)];
    byId("tiles-grid").append(el("img", { src: imageAddress(painting.id), alt: "", style: `opacity:${[0.85, 0.5, 0.7][k % 3]}` }));
  }
  const rows = [
    ["Test set:", `${card.test_paintings} unseen paintings`],
    ["Painter accuracy:", el("b", {}, `${(100 * card.accuracy).toFixed(1)}%`)],
    ["Recognition:", `${card.known_recognised} of ${card.known_photos} known`],
    ["False accepts:", `${card.false_accepts} of ${card.unknown_photos} unknown`],
    ["Gallery:", `${count} paintings`],
  ];
  byId("model-card-rows").append(...rows.flatMap(([name, value]) => [el("span", {}, name), el("span", {}, value)]));
}

function fillSequence() {
  STEP_LABELS.forEach((label, k) => {
    byId("sequence-rows").append(el("div", { class: "sequence-row" }, el("b", {}, `STEP ${two(k)}`), el("i", {}, label), el("span", {}, `${STEP_SECONDS[k]} s`)));
  });
  RAIL.forEach((label, k) => byId("rail").append(el("span", {}, `${two(k)} ${label}`)));
}

function setReady(ready) {
  byId("choose").disabled = !ready;
  byId("drop").classList.toggle("waiting", !ready);
}

function rest() {
  showScreen("rest");
  markRail(0);
  restStatus("IDLE");
  log(`gallery descriptors loaded · ${number.format(gallery.size)} paintings · classifier ${card.model}`, "awaiting a painting");
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

// Start a worker and wait until it is ready; other messages go to onMessage.
function startWorker(start, onMessage) {
  const worker = new Worker("worker.js", { type: "module" });
  return new Promise((resolve, reject) => {
    worker.onerror = (event) => reject(new Error(event.message || "a worker could not start"));
    worker.onmessage = ({ data }) => {
      if (data.type === "ready") {
        resolve(worker);
      } else if (data.type === "error" && data.analysis === undefined) {
        reject(new Error(data.text));
      } else {
        onMessage(data);
      }
    };
    worker.postMessage({ type: "start", ...start });
  });
}

async function startServiceWorker() {
  if (!("serviceWorker" in navigator)) {
    return;
  }
  const hadOne = navigator.serviceWorker.controller !== null;
  navigator.serviceWorker.addEventListener("controllerchange", () => {
    // A new build has replaced the saved copy: start again with its files.
    if (hadOne && screen === "rest") {
      window.location.reload();
    }
  });
  try {
    await navigator.serviceWorker.register("sw.js");
    await navigator.serviceWorker.ready;
  } catch (error) {
    // Without it everything still works, only without the saved copy.
    console.warn("no service worker:", error);
  }
}

async function getJson(address) {
  const response = await fetch(address);
  if (!response.ok) {
    throw new Error(`cannot load ${address} (${response.status})`);
  }
  return response.json();
}

async function load() {
  setReady(false);
  restStatus("LOADING");
  await startServiceWorker();
  let listing;
  [listing, card] = await Promise.all([getJson("data/gallery.json"), getJson("data/model_card.json")]);
  galleryFiles = listing.files;
  gallery = new Map(listing.paintings.map((painting) => [painting.id, painting]));
  fillRestScreen();

  let filesLoaded = 0;
  let pythonText = "loading python";
  const showProgress = () => log(`${pythonText} · loading gallery ${filesLoaded} of ${galleryFiles}`, "the first visit takes a minute or two");
  const onMessage = (message) => {
    if (message.type === "progress") {
      pythonText = message.text;
      showProgress();
    } else if (message.type === "gallery-file") {
      filesLoaded += 1;
      showProgress();
    } else {
      receive(message);
    }
  };
  showProgress();

  // The first worker fills the cache with Pyodide, so the others do not
  // download it again.
  painter = await startWorker({ kind: "painter" }, onMessage);
  pythonText = "python and the classifier ready";
  showProgress();
  const starts = [];
  for (let k = 0; k < SEARCH_WORKERS; k++) {
    const files = Array.from({ length: galleryFiles }, (_, file) => file).filter((file) => file % SEARCH_WORKERS === k);
    starts.push(startWorker({ kind: "search", files }, onMessage));
  }
  searchers = await Promise.all(starts);
  rest();
  setReady(true);
}

// ---------------------------------------------------------------------------
// One analysis
// ---------------------------------------------------------------------------

function newAnalysis() {
  if (analysis) {
    for (const step of Object.values(analysis.steps)) {
      Object.values(step.urls).forEach((url) => URL.revokeObjectURL(url));
    }
  }
  return {
    id: (analysis?.id ?? 0) + 1,
    started: performance.now(),
    steps: {},            // the data of every step that is ready
    parts: [],            // the answers of the search workers
    searched: 0,          // paintings compared so far, by all the workers
    painterDone: false,
  };
}

function imageType(bytes) {
  if (bytes[0] === 0xff && bytes[1] === 0xd8) {
    return "JPEG";
  }
  const png = [0x89, 0x50, 0x4e, 0x47];
  return png.every((value, k) => bytes[k] === value) ? "PNG" : null;
}

async function open(file) {
  if (!file || byId("choose").disabled || screen !== "rest") {
    return;
  }
  if (file.size > MAX_FILE_BYTES) {
    log(`${file.name} is ${(file.size / 1e6).toFixed(0)} MB: the limit is ${MAX_FILE_BYTES / 1e6} MB`, "choose a smaller file", true);
    return;
  }
  const data = await file.arrayBuffer();
  if (!imageType(new Uint8Array(data))) {
    log(`${file.name} is not a JPEG or PNG image`, "choose another file", true);
    return;
  }

  analysis = newAnalysis();
  setReady(false);
  restStatus("READING");
  log(`reading ${file.name}`, "one moment");
  analysis.data = data;
  painter.postMessage({ type: "analyse", analysis: analysis.id, data, fileName: file.name });
}

// A message of a worker about an analysis.
function receive(message) {
  if (!analysis || message.analysis !== analysis.id || analysis.failed) {
    return;
  }
  if (message.type === "error") {
    fail(message.text);
  } else if (message.type === "step") {
    addStep(message.step);
  } else if (message.type === "searched") {
    analysis.searched += message.added;
    showSearch();
  } else if (message.type === "part") {
    analysis.parts.push(message.part);
    finishSearch();
  } else if (message.type === "painter-done") {
    analysis.painterDone = true;
    finishSearch();
  }
}

function addStep(step) {
  step.urls = {};
  for (const [name, bytes] of Object.entries(step.images)) {
    const type = bytes[0] === 0x89 ? "image/png" : "image/jpeg";
    step.urls[name] = URL.createObjectURL(new Blob([bytes], { type }));
  }
  delete step.images;
  analysis.steps[step.step] = step;
  if (step.step === 0) {
    // Step 0 has read the file, so it is not damaged. The search needs no
    // other step and starts now, while the other steps are on the screen.
    searchers.forEach((worker) => worker.postMessage({ type: "search", analysis: analysis.id, data: analysis.data }));
    play();
  }
}

// When every part of the gallery is searched, the painter worker puts the
// parts together: steps 6 and 8.
function finishSearch() {
  if (analysis.painterDone && analysis.parts.length === searchers.length) {
    const seconds = (performance.now() - analysis.started) / 1000;
    painter.postMessage({ type: "finish", analysis: analysis.id, parts: analysis.parts, seconds });
    showSearch();
  }
}

function showSearch() {
  const done = analysis.parts.length === searchers.length;
  byId("search-log").textContent = done
    ? `> gallery searched · ${number.format(gallery.size)} paintings`
    : `> searching the gallery in parallel · ${number.format(analysis.searched)} of ${number.format(gallery.size)}`;
}

function fail(text) {
  analysis.failed = true;
  player.running = false;
  rest();
  setReady(true);
  log(`this image cannot be analysed: ${text}`, "choose another file", true);
}

// ---------------------------------------------------------------------------
// The player: which step is on the screen, and how far it is
// ---------------------------------------------------------------------------

const player = {
  running: false,
  order: [],        // the steps of this photo; a small one has only 0, 6 and 8
  position: 0,      // index in order
  time: 0,          // seconds since the current step began
  speed: 1,
  paused: false,
  scene: null,      // { node, draw } on the screen
  leaving: null,    // the scene fading out
  last: 0,
};

function play() {
  const small = !analysis.steps[0].data.painter_possible;
  Object.assign(player, {
    running: true, order: small ? [0, 6, 8] : [0, 1, 2, 3, 4, 5, 6, 7, 8],
    position: 0, time: 0, speed: 1, paused: false, scene: null, leaving: null, last: performance.now(),
  });
  byId("scenes").replaceChildren();
  byId("canvas").classList.remove("paused");
  showSearch();
  showScreen("analysis");
  enterStep();
  requestAnimationFrame(tick);
}

function currentStep() {
  return player.order[player.position];
}

function enterStep() {
  const step = currentStep();
  player.time = 0;
  markRail(step);
  const context = { steps: analysis.steps, step: analysis.steps[step], gallery, card };
  if (step === RESULT_STEP) {
    const scene = resultScene({ ...context, onAgain: again, onReplay: play, onEveryStep: openStills });
    byId("result-content").replaceChildren(...scene.nodes);
    player.scene = { draw: scene.draw };
    scene.draw(calm.matches ? STEP_SECONDS[step] : 0);
    showScreen("result");
    return;
  }
  player.leaving?.node.remove();
  player.leaving = player.scene;
  const scene = SCENES[step](context);
  const node = el("div", { class: "scene" });
  node.append(...scene.nodes);
  byId("scenes").append(node);
  player.scene = { node, draw: scene.draw };
}

// The result of the next step may not be ready yet. The screen then waits and
// says so; it never shows a value that has not been computed.
function nextIsReady() {
  return analysis.steps[player.order[player.position + 1]] !== undefined;
}

function showClock(waiting) {
  const before = player.order.slice(0, player.position).reduce((sum, step) => sum + STEP_SECONDS[step], 0);
  const total = player.order.reduce((sum, step) => sum + STEP_SECONDS[step], 0);
  const clock = (seconds) => `${two(Math.floor(seconds / 60))}:${two(Math.floor(seconds % 60))}`;
  const elapsed = el("span", {}, "ELAPSED ", el("span", { class: "bright" }, clock(before + player.time)), ` / ${clock(total)}`);
  if (currentStep() === RESULT_STEP) {
    setStatus(elapsed, el("span", { class: "gold" }, "COMPLETE"));
    return;
  }
  let word = "ANALYSING";
  if (player.paused) {
    word = "PAUSED";
  } else if (waiting) {
    word = `MEASURING STEP ${two(player.order[player.position + 1])}`;
  }
  setStatus(elapsed, "SPACE PAUSE · → NEXT · HOLD → 4×", el("span", { class: "gold" }, word));
}

function tick(now) {
  if (!player.running) {
    return;
  }
  // A hidden tab stops the frames; the animation continues where it was.
  const passed = Math.min(0.1, (now - player.last) / 1000);
  player.last = now;
  const length = STEP_SECONDS[currentStep()];
  if (!player.paused) {
    player.time = Math.min(length, player.time + passed * player.speed);
  }

  player.scene.draw(calm.matches ? length : player.time);
  if (player.scene.node) {
    const shown = Math.min(1, player.time / FADE_SECONDS);
    player.scene.node.style.opacity = shown;
    if (player.leaving) {
      player.leaving.node.style.opacity = 1 - shown;
      if (shown === 1) {
        player.leaving.node.remove();
        player.leaving = null;
      }
    }
  }

  const finished = player.time >= length;
  const isLast = player.position === player.order.length - 1;
  showClock(finished && !isLast && !nextIsReady());
  if (finished && isLast) {
    player.running = false;
    return;
  }
  if (finished && nextIsReady()) {
    player.position += 1;
    enterStep();
  }
  requestAnimationFrame(tick);
}

function skip() {
  if (player.running && currentStep() !== RESULT_STEP) {
    player.paused = false;
    byId("canvas").classList.remove("paused");
    // The step ends now; if the next one is not ready, its final frame stays.
    player.time = STEP_SECONDS[currentStep()];
  }
}

function again() {
  rest();
  setReady(true);
  byId("choose").focus();
}

// ---------------------------------------------------------------------------
// Every step, as still images
// ---------------------------------------------------------------------------

function openStills() {
  byId("steps-body").replaceChildren(...stillSteps({ steps: analysis.steps, gallery, card }));
  byId("steps-body").scrollTop = 0;
  byId("steps").hidden = false;
  byId("result").inert = true;
  byId("steps-close").focus();
}

function closeStills() {
  byId("steps").hidden = true;
  byId("result").inert = false;
}

// ---------------------------------------------------------------------------
// Mouse and keyboard
// ---------------------------------------------------------------------------

let arrowTimer = null;

function onKeyDown(event) {
  if (event.key === "Escape" && !byId("steps").hidden) {
    closeStills();
    return;
  }
  if (screen !== "analysis") {
    return;
  }
  if (event.key === " ") {
    event.preventDefault();
    player.paused = !player.paused;
    byId("canvas").classList.toggle("paused", player.paused);
  } else if (event.key === "ArrowRight" && !event.repeat) {
    // Held down it plays faster; a short press goes to the next step.
    arrowTimer = setTimeout(() => {
      arrowTimer = null;
      player.speed = FAST;
    }, HOLD_MILLISECONDS);
  }
}

function onKeyUp(event) {
  if (event.key !== "ArrowRight") {
    return;
  }
  if (arrowTimer !== null) {
    clearTimeout(arrowTimer);
    arrowTimer = null;
    skip();
  }
  player.speed = 1;
}

function connectUpload() {
  const drop = byId("drop");
  byId("choose").addEventListener("click", () => byId("file").click());
  byId("file").addEventListener("change", (event) => {
    open(event.target.files[0]);
    // Lets the same file be chosen again.
    event.target.value = "";
  });
  // Without these the browser would leave the page to open a dropped file.
  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("drop", (event) => event.preventDefault());
  drop.addEventListener("dragover", () => drop.classList.add("over"));
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (event) => {
    drop.classList.remove("over");
    open(event.dataTransfer.files[0]);
  });
}

window.addEventListener("resize", scaleCanvas);
window.addEventListener("keydown", onKeyDown);
window.addEventListener("keyup", onKeyUp);
window.addEventListener("blur", () => { player.speed = 1; });
byId("steps-close").addEventListener("click", closeStills);
scaleCanvas();
fillSequence();
connectUpload();
showScreen("rest");
markRail(0);
load().catch((error) => {
  console.error(error);
  restStatus("STOPPED");
  log(`the console could not load: ${error.message}`, "check the connection and reload the page", true);
});
