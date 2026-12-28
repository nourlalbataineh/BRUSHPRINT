// Service worker: keeps a copy of everything the console loads, so after one
// visit it starts quickly and works on a weak connection or without one.

// scripts/build_web.py replaces "dev" by a number computed from the site's
// files. The browser checks this file on every visit; when the number has
// changed, the old copy is deleted and the page loads the new build.
const BUILD = "57f831e53e4d";
const SITE_CACHE = `brushprint-${BUILD}`;
// Pyodide's address contains its version, so its copy stays valid across builds.
const PYODIDE_CACHE = "pyodide";
const PYODIDE_HOST = "cdn.jsdelivr.net";

// The page's own files. On the first visit the browser loads them before this
// worker runs, so they are saved here. The data is saved when it is first used.
const PAGE_FILES = [
  "./",
  "app.js",
  "assets/bg_analysis.jpg",
  "assets/bg_rest.jpg",
  "assets/bg_result.jpg",
  "assets/linen.jpg",
  "assets/paper.jpg",
  "config.js",
  "fonts/courier-prime-latin-400-italic.woff2",
  "fonts/courier-prime-latin-400-normal.woff2",
  "fonts/courier-prime-latin-700-normal.woff2",
  "fonts/ibm-plex-mono-latin-300-italic.woff2",
  "fonts/ibm-plex-mono-latin-300-normal.woff2",
  "fonts/ibm-plex-mono-latin-400-italic.woff2",
  "fonts/ibm-plex-mono-latin-400-normal.woff2",
  "fonts/ibm-plex-mono-latin-500-normal.woff2",
  "scenes.js",
  "style.css",
  "vendor/jsquash-jpeg/codec/dec/mozjpeg_dec.js",
  "vendor/jsquash-jpeg/codec/dec/mozjpeg_dec.wasm",
  "vendor/jsquash-jpeg/decode.js",
  "vendor/jsquash-jpeg/meta.js",
  "vendor/jsquash-jpeg/utils.js",
  "worker.js",
];

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(SITE_CACHE);
    // "no-cache" asks the server whether a file has changed. Without it the
    // browser may hand over its own copy from just before a new build.
    await cache.addAll(PAGE_FILES.map((file) => new Request(file, { cache: "no-cache" })));
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    for (const name of await caches.keys()) {
      if (name.startsWith("brushprint-") && name !== SITE_CACHE) {
        await caches.delete(name);
      }
    }
    // The page that installed this worker uses it at once, so the first
    // visit already fills the cache.
    await self.clients.claim();
  })());
});

async function savedFirst(request, cacheName) {
  const cache = await caches.open(cacheName);
  const saved = await cache.match(request);
  if (saved) {
    return saved;
  }
  const response = await fetch(request, { cache: "no-cache" });
  if (response.ok) {
    await cache.put(request, response.clone());
  }
  return response;
}

self.addEventListener("fetch", (event) => {
  const { request } = event;
  const url = new URL(request.url);
  if (request.method !== "GET") {
    return;
  }
  if (url.hostname === PYODIDE_HOST) {
    event.respondWith(savedFirst(request, PYODIDE_CACHE));
  } else if (url.origin === self.location.origin) {
    event.respondWith(savedFirst(request, SITE_CACHE));
  }
});
