// Loads the built Firefox background bundle in a simulated Gecko page and drives
// a message through the real router -> in-page inference host path.
import fs from "node:fs";
import path from "node:path";
import { Window } from "happy-dom";

const dist = new URL("./dist-firefox", import.meta.url).pathname;
const win = new Window({ url: "moz-extension://ssn-test/popup.html" });

globalThis.window = win;
globalThis.document = win.document;
globalThis.self = win;
globalThis.location = win.location;

const listeners = [];
const storage = new Map();

function promisify(impl) {
  return (...args) => new Promise((resolve) => resolve(impl(...args)));
}

// Firefox surface: `browser` = Promise API, `chrome` = callback alias, no offscreen.
const browserApi = {
  runtime: {
    getURL: (p) => `moz-extension://ssn-test/${p.replace(/^\/+/, "")}`,
    id: "ssn-test",
    onMessage: { addListener: (fn) => listeners.push(fn) },
    onStartup: { addListener: () => {} },
    onInstalled: { addListener: () => {} },
    onSuspend: { addListener: () => {} },
    sendMessage: async () => {
      throw new Error("Could not establish connection. Receiving end does not exist.");
    },
  },
  storage: {
    local: {
      get: promisify((k) => (k ? storage.get(k) : Object.fromEntries(storage))),
      set: promisify((o) => { for (const [k, v] of Object.entries(o)) storage.set(k, v); }),
      remove: promisify((k) => storage.delete(k)),
      clear: promisify(() => storage.clear()),
    },
    sync: {
      get: promisify(() => ({})),
      set: promisify(() => {}),
    },
    onChanged: { addListener: () => {} },
  },
  tabs: {
    query: async () => [],
    get: async () => ({ id: 1 }),
    onRemoved: { addListener: () => {} },
    sendMessage: async () => { throw new Error("no receiver"); },
  },
  action: {
    setBadgeText: promisify(() => {}),
    setBadgeBackgroundColor: promisify(() => {}),
  },
  scripting: {
    registerContentScripts: promisify(() => {}),
    unregisterContentScripts: promisify(() => {}),
    getRegisteredContentScripts: async () => [],
    executeScript: promisify(() => []),
    insertCSS: promisify(() => {}),
  },
  permissions: { request: promisify(() => true) },
};

const chromeAlias = {
  runtime: {
    ...browserApi.runtime,
    getURL: browserApi.runtime.getURL,
    getContexts: undefined,
  },
  storage: browserApi.storage,
  tabs: browserApi.tabs,
  action: browserApi.action,
  scripting: browserApi.scripting,
  permissions: browserApi.permissions,
};

globalThis.browser = browserApi;
globalThis.chrome = chromeAlias;

globalThis.fetch = async (url) => {
  const u = String(url).replace("moz-extension://ssn-test/", "");
  const file = path.join(dist, u);
  if (!fs.existsSync(file)) return new Response("not found", { status: 404 });
  return new Response(fs.readFileSync(file), { status: 200 });
};

const code = fs.readFileSync(path.join(dist, "background.js"), "utf8");
const vm = await import("node:vm");
vm.runInThisContext(code, { filename: "background.js" });

console.log("listeners registered:", listeners.length);
console.log("offscreen api on chrome:", "offscreen" in chromeAlias);

function send(message) {
  return new Promise((resolve) => {
    let answered = false;
    for (const fn of listeners) {
      const ret = fn(message, { url: "https://www.youtube.com/watch?v=x" }, (resp) => {
        answered = true;
        resolve(resp);
      });
      if (ret === true) return;
    }
    setTimeout(() => resolve(answered ? "(answered)" : "(no sync/async answer)"), 800);
  });
}

const info = await send({ type: "GET_MODEL_INFO" });
console.log("GET_MODEL_INFO ->", JSON.stringify(info));

const cache = await send({
  type: "ENCODE_AUDIO_BATCH",
  audioBase64: "",
  mimeType: "audio/webm",
});
console.log("ENCODE_AUDIO_BATCH ->", JSON.stringify(cache).slice(0, 220));

const pcmRaw = fs.readFileSync("/root/.hermes/cache/scratch/pcm.raw");
const pcmResp = await send({
  type: "ENCODE_AUDIO_BATCH",
  mediaKey: "verify:pcm",
  pcmFloat32Base64: pcmRaw.toString("base64"),
  pcmSampleRate: 16000,
  decodeStartSec: 0,
  keepStartSec: 0,
  keepEndSec: 30,
  totalDuration: 30,
  backendPreference: "wasm",
});
const pcmBrief = { ...pcmResp };
for (const k of ["feats4HzBase64", "acoustic4HzBase64", "filledMask4HzBase64"]) {
  if (pcmBrief[k]) pcmBrief[k] = `<${pcmBrief[k].length} chars>`;
}
console.log("ENCODE pcm ->", JSON.stringify(pcmBrief).slice(0, 500));

const predictResp = await send({
  type: "PREDICT_SPONSOR_HEAD",
  mediaKey: "verify:pcm",
  islandStartSec: 0,
  islandEndSec: 30,
  totalDuration: 30,
  sponsorThreshold: 0.85,
  otherThreshold: 0.85,
  backendPreference: "wasm",
});
console.log("PREDICT ->", JSON.stringify(predictResp).slice(0, 400));