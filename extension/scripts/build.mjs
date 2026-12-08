import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const publicDir = path.join(rootDir, "public");
const firefox = process.argv.includes("--firefox");
const distDir = path.join(rootDir, firefox ? "dist-firefox" : "dist");
const ortDistDir = path.join(rootDir, "node_modules/onnxruntime-web/dist");

const watch = process.argv.includes("--watch");
const devMode = watch || process.argv.includes("--dev");
const MAX_PROD_BUNDLE_BYTES = 68 * 1024 * 1024;
const MANIFEST_FILE = firefox ? "manifest.firefox.json" : "manifest.json";

/** Firefox build: `chrome.*` is a callback-only alias there; point it at the
 *  Promise-based `browser.*` namespace so the shared source just works. The
 *  Chromium build never gets this banner. */
const GECKO_SHIM = firefox
  ? "(function(){try{if(typeof browser!=='undefined'&&typeof chrome!=='undefined'){for(var k in browser){try{chrome[k]=browser[k]}catch(e){}}}}catch(e){}})();"
  : "";

/** Chromium runs inference in an offscreen document; Gecko has no such API, so
 *  the background page itself hosts the ONNX runtime. This swaps the module
 *  the background imports accordingly. */
const localInferencePlugin = {
  name: "local-inference-alias",
  setup(build) {
    build.onResolve({ filter: /^#offscreen-host$/ }, () => ({
      path: path.join(
        rootDir,
        firefox
          ? "src/background/offscreen-host.gecko.ts"
          : "src/background/offscreen-host.chromium.ts"
      ),
    }));
  },
};

function copyFileIfChanged(src, dest) {
  const srcStat = fs.statSync(src);
  if (fs.existsSync(dest)) {
    const destStat = fs.statSync(dest);
    if (destStat.size === srcStat.size && destStat.mtimeMs >= srcStat.mtimeMs) {
      return;
    }
  }
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  fs.copyFileSync(src, dest);
}

function copyDirRecursive(src, dest) {
  fs.mkdirSync(dest, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    if (entry.name === "README.md" || entry.name === ".gitkeep") continue;
    const srcPath = path.join(src, entry.name);
    const destPath = path.join(dest, entry.name);
    if (entry.isDirectory()) {
      copyDirRecursive(srcPath, destPath);
    } else {
      copyFileIfChanged(srcPath, destPath);
    }
  }
}

function removeStaleSourceMaps(dir) {
  if (!fs.existsSync(dir)) return;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      removeStaleSourceMaps(fullPath);
    } else if (entry.name.endsWith(".map")) {
      fs.rmSync(fullPath, { force: true });
    }
  }
}

function computeDirSize(dir) {
  if (!fs.existsSync(dir)) return 0;
  let total = 0;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      total += computeDirSize(fullPath);
    } else {
      total += fs.statSync(fullPath).size;
    }
  }
  return total;
}

function copyOrtRuntimeAssets() {
  const targetOrtDir = path.join(distDir, "ort");
  fs.mkdirSync(targetOrtDir, { recursive: true });
  // onnxruntime-web ("onnxruntime-web/webgpu") uses the asyncify WASM runtime
  const requiredFiles = [
    "ort-wasm-simd-threaded.asyncify.mjs",
    "ort-wasm-simd-threaded.asyncify.wasm",
  ];
  const allowedSet = new Set(requiredFiles);
  for (const existing of fs.readdirSync(targetOrtDir)) {
    if (!allowedSet.has(existing)) {
      fs.rmSync(path.join(targetOrtDir, existing), { force: true });
    }
  }
  for (const file of requiredFiles) {
    const src = path.join(ortDistDir, file);
    if (fs.existsSync(src)) {
      copyFileIfChanged(src, path.join(targetOrtDir, file));
    } else {
      throw new Error(`[build] missing required ORT asset: ${src}`);
    }
  }
}

function copyStaticAssets() {
  fs.mkdirSync(distDir, { recursive: true });
  copyDirRecursive(publicDir, distDir);
  if (firefox) {
    // Ship the Gecko manifest as manifest.json; drop the Chromium one.
    fs.copyFileSync(
      path.join(publicDir, MANIFEST_FILE),
      path.join(distDir, "manifest.json")
    );
    fs.rmSync(path.join(distDir, "manifest.firefox.json"), { force: true });
  }
  copyOrtRuntimeAssets();
}

const manifestJson = JSON.parse(
  fs.readFileSync(path.join(publicDir, MANIFEST_FILE), "utf8")
);
const extensionVersion =
  typeof manifestJson.version === "string" && manifestJson.version.trim()
    ? manifestJson.version.trim()
    : "0.0.0";
const sharedDefine = {
  __SSN_EXTENSION_VERSION__: JSON.stringify(extensionVersion),
  __SSN_FIREFOX__: firefox ? "true" : "false",
};

/** @type {esbuild.BuildOptions[]} */
const buildTargets = [
  {
    entryPoints: [path.join(rootDir, "src/background/index.ts")],
    outfile: path.join(distDir, "background.js"),
    bundle: true,
    minify: !devMode,
    format: "esm",
    target: "chrome116",
    sourcemap: devMode,
    define: sharedDefine,
  },
  {
    entryPoints: [path.join(rootDir, "src/offscreen/index.ts")],
    outfile: path.join(distDir, "offscreen.js"),
    bundle: true,
    minify: !devMode,
    format: "esm",
    target: "chrome116",
    sourcemap: devMode,
    define: sharedDefine,
  },
  {
    entryPoints: [path.join(rootDir, "src/content/index.ts")],
    outfile: path.join(distDir, "content.js"),
    bundle: true,
    minify: !devMode,
    format: "iife",
    target: "chrome116",
    sourcemap: devMode,
    define: sharedDefine,
  },
  {
    entryPoints: [path.join(rootDir, "src/injected/media-hook.ts")],
    outfile: path.join(distDir, "injected.js"),
    bundle: true,
    minify: !devMode,
    format: "iife",
    target: "chrome116",
    sourcemap: devMode,
    define: sharedDefine,
  },
  {
    entryPoints: [path.join(rootDir, "src/popup/index.ts")],
    outfile: path.join(distDir, "popup.js"),
    bundle: true,
    minify: !devMode,
    format: "iife",
    target: "chrome116",
    sourcemap: devMode,
    define: sharedDefine,
  },
];

// Gecko build: retarget every bundle, inject the chrome->browser shim, and drop
// the offscreen document (inference runs inside the background page instead).
for (const target of buildTargets) {
  target.plugins = [localInferencePlugin];
  if (firefox) {
    target.target = "firefox128";
    target.banner = { js: GECKO_SHIM };
    if (target.outfile.endsWith("background.js")) {
      target.format = "iife";
    }
  }
}
if (firefox) {
  const offscreenIdx = buildTargets.findIndex((t) =>
    t.outfile.endsWith("offscreen.js")
  );
  if (offscreenIdx >= 0) buildTargets.splice(offscreenIdx, 1);
}

async function main() {
  fs.mkdirSync(distDir, { recursive: true });
  if (!devMode) {
    removeStaleSourceMaps(distDir);
  }
  copyStaticAssets();

  if (watch) {
    const contexts = await Promise.all(buildTargets.map((cfg) => esbuild.context(cfg)));
    await Promise.all(contexts.map((ctx) => ctx.watch()));
    fs.watch(publicDir, { recursive: true }, () => {
      try {
        copyStaticAssets();
        console.log("[watch] synced public assets");
      } catch (err) {
        console.error("[watch] failed to sync assets:", err);
      }
    });
    console.log("[watch] listening for changes...");
  } else {
    await Promise.all(buildTargets.map((cfg) => esbuild.build(cfg)));
    if (firefox) {
      fs.rmSync(path.join(distDir, "offscreen.html"), { force: true });
      fs.rmSync(path.join(distDir, "offscreen.js"), { force: true });
      fs.rmSync(path.join(distDir, "offscreen.js.map"), { force: true });
    }
    const totalBytes = computeDirSize(distDir);
    const totalMb = (totalBytes / (1024 * 1024)).toFixed(2);
    console.log(
      `Built SponsorSkipperNet extension (${devMode ? "dev" : "production, no sourcemaps"}) to ${distDir} (${totalMb} MB)`
    );
    if (!devMode && totalBytes > MAX_PROD_BUNDLE_BYTES) {
      console.warn(
        `[build] WARNING: dist/ size (${totalMb} MB) exceeds 60 MB production target.`
      );
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
