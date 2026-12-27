// Service worker: keeps a copy of everything the console loads, so after one
// visit it starts quickly and works on a weak connection or without one.

// scripts/build_web.py replaces "dev" by a number computed from the site's
// files. The browser checks this file on every visit; when the number has
// changed, the old copy is deleted and the page loads the new build.
const BUILD = "dev";
const SITE_CACHE = `brushprint-${BUILD}`;
// Pyodide's address contains its version, so its copy stays valid across builds.
const PYODIDE_CACHE = "pyodide";
const PYODIDE_HOST = "cdn.jsdelivr.net";

self.addEventListener("install", () => self.skipWaiting());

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
  const response = await fetch(request);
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
