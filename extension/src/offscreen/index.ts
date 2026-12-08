/**
 * Chrome MV3 Offscreen Document: 100% local WebGPU/WASM ONNX inference engine
 * running SenseVoice-Small Encoder (`models/sensevoice_encoder.onnx`) and
 * SponsorSkipperNet V1 (1Hz) or V2 (4Hz + 8-dim acoustic + ActionFormer offsets) Head.
 *
 * Accepts either encoded audio container batches (`audioBase64`: fMP4, WebM, MP3, OGG, WAV)
 * or live-captured raw Float32 mono PCM (`pcmFloat32Base64`).
 */

import * as ort from "onnxruntime-web/webgpu";
import { computeChunkCooldownMs } from "../core/compute-throttle";
import {
  ACOUSTIC_FEAT_DIM,
  type CmvnStats,
  computeAcousticBoundaryFeaturesSlice,
  extractSenseVoiceFrontendWithFbank,
  FBANK_FRAME_LENGTH_SAMPLES,
  FBANK_SAMPLE_RATE,
  parseCmvnJson,
} from "../core/fbank";
import {
  accumulateEncoderOutputToGrid,
  buildOverlappingSubChunkPlan,
  buildPositionFeatures,
  decodeSegmentsFromProbs,
  downsample4HzTo1Hz,
  POS_FEAT_DIM,
  SENSEVOICE_HIDDEN_DIM,
  SPONSOR_V2_HZ,
  SPONSOR_V2_STEP_SEC,
} from "../core/sponsor-decoder";
import { base64ToFloat32Array, base64ToUint8Array, downmixToMono } from "../core/wav";
import { MODEL_CATEGORIES } from "../shared/categories";
import type {
  ClearOffscreenVideoCacheRequest,
  EncodeAudioBatchRequest,
  EncodeAudioBatchResponse,
  GetModelInfoResponse,
  PredictSponsorHeadRequest,
  PredictSponsorHeadResponse,
  ReloadSponsorHeadResponse,
  SetBatteryPauseRequest,
} from "../shared/messages";
import { loadCustomSponsorHead } from "../shared/storage";
import type {
  ActiveInferenceBackend,
  CustomHeadInfo,
  InferenceBackendPreference,
} from "../shared/types";
import { checkBatteryPause, getBatteryWorkSignal, setBatteryPause } from "./battery-pause";

// Critical for MV3 offscreen (no COOP/COEP SharedArrayBuffer -> single-threaded WASM)
ort.env.wasm.wasmPaths = {
  wasm: chrome.runtime.getURL("ort/ort-wasm-simd-threaded.asyncify.wasm"),
};
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

const MODEL_CMVN_PATH = "models/sensevoice_cmvn.json";
const MODEL_ENCODER_PATH = "models/sensevoice_encoder.onnx";
const MODEL_HEAD_PATH = "models/sponsor_head.onnx";
const MODEL_HEAD_META_PATH = "models/sponsor_head_meta.json";

const NUM_CLASSES = MODEL_CATEGORIES.length;
const MAX_CACHED_VIDEOS = 2;
const MAX_WINDOW_SEC = 1200;

interface NavigatorWithGpu extends Navigator {
  gpu?: {
    requestAdapter?: (options?: {
      powerPreference?: "low-power" | "high-performance";
    }) => Promise<unknown | null>;
  };
}

interface MediaFeatureCache {
  capacityBins: number;
  feats4Hz: Float32Array;
  acoustic4Hz: Float32Array;
  filledMask4Hz: Uint8Array;
}

const mediaFeatureCaches = new Map<string, MediaFeatureCache>();

let cmvnStats: CmvnStats | null = null;

let encoderSession: ort.InferenceSession | null = null;
let encoderBackend: ActiveInferenceBackend = "unknown";
let encoderPreference: InferenceBackendPreference | null = null;

let headSession: ort.InferenceSession | null = null;
let headBackend: ActiveInferenceBackend = "unknown";
let headPreference: InferenceBackendPreference | null = null;
let headIsV2 = false;

let activeBackend: ActiveInferenceBackend = "unknown";
let currentPreference: InferenceBackendPreference = "auto";
let cachedBuiltinHeadSize = 0;
let cachedBuiltinHeadName = "Built-in SponsorSkipperNet (sponsor_head.onnx)";
let builtinMetaLoaded = false;

let headInfo: CustomHeadInfo = {
  isCustom: false,
  name: cachedBuiltinHeadName,
  sizeBytes: 0,
  updatedAt: 0,
};

let inferenceQueue: Promise<unknown> = Promise.resolve();
const mediaCooldownAborts = new Map<string, AbortController>();
let webGpuPowerPrefApplied = false;

function getOrCreateMediaAbortController(mediaKey: string): AbortController {
  let ctrl = mediaCooldownAborts.get(mediaKey);
  if (!ctrl || ctrl.signal.aborted) {
    ctrl = new AbortController();
    mediaCooldownAborts.set(mediaKey, ctrl);
  }
  return ctrl;
}

function cancelMediaCooldown(mediaKey?: string): void {
  if (mediaKey) {
    const ctrl = mediaCooldownAborts.get(mediaKey);
    if (ctrl) {
      ctrl.abort();
      mediaCooldownAborts.delete(mediaKey);
    }
    return;
  }
  for (const ctrl of mediaCooldownAborts.values()) {
    ctrl.abort();
  }
  mediaCooldownAborts.clear();
}

async function sleepCooldown(
  ms: number,
  batterySignal: AbortSignal,
  mediaSignal: AbortSignal
): Promise<void> {
  if (ms <= 0 || mediaSignal.aborted) return;
  batterySignal.throwIfAborted();

  await new Promise<void>((resolve, reject) => {
    const onBatteryAbort = () => {
      cleanup();
      reject(batterySignal.reason ?? new Error("Paused on battery power"));
    };
    const onMediaAbort = () => {
      cleanup();
      resolve();
    };
    const timer = globalThis.setTimeout(() => {
      cleanup();
      resolve();
    }, ms);

    const cleanup = () => {
      globalThis.clearTimeout(timer);
      batterySignal.removeEventListener("abort", onBatteryAbort);
      mediaSignal.removeEventListener("abort", onMediaAbort);
    };

    batterySignal.addEventListener("abort", onBatteryAbort, { once: true });
    mediaSignal.addEventListener("abort", onMediaAbort, { once: true });
  });
}

function enqueueInference<T>(fn: () => Promise<T>): Promise<T> {
  const next = inferenceQueue.then(fn, fn);
  inferenceQueue = next.catch(() => undefined);
  return next;
}

function getOrCreateMediaCache(
  mediaKey: string,
  requiredBins: number
): MediaFeatureCache {
  const needed = Math.max(SPONSOR_V2_HZ, Math.ceil(requiredBins));
  let entry = mediaFeatureCaches.get(mediaKey);

  if (entry) {
    mediaFeatureCaches.delete(mediaKey);
    mediaFeatureCaches.set(mediaKey, entry);

    if (needed > entry.capacityBins) {
      const nextCap = Math.max(needed, Math.ceil(entry.capacityBins * 1.25));
      const nextFeats = new Float32Array(nextCap * SENSEVOICE_HIDDEN_DIM);
      nextFeats.set(entry.feats4Hz, 0);
      const nextAc = new Float32Array(nextCap * ACOUSTIC_FEAT_DIM);
      nextAc.set(entry.acoustic4Hz, 0);
      const nextMask = new Uint8Array(nextCap);
      nextMask.set(entry.filledMask4Hz, 0);
      entry.capacityBins = nextCap;
      entry.feats4Hz = nextFeats;
      entry.acoustic4Hz = nextAc;
      entry.filledMask4Hz = nextMask;
    }
    return entry;
  }

  while (mediaFeatureCaches.size >= MAX_CACHED_VIDEOS) {
    const oldestKey = mediaFeatureCaches.keys().next().value;
    if (oldestKey !== undefined) {
      mediaFeatureCaches.delete(oldestKey);
    } else {
      break;
    }
  }

  entry = {
    capacityBins: needed,
    feats4Hz: new Float32Array(needed * SENSEVOICE_HIDDEN_DIM),
    acoustic4Hz: new Float32Array(needed * ACOUSTIC_FEAT_DIM),
    filledMask4Hz: new Uint8Array(needed),
  };
  mediaFeatureCaches.set(mediaKey, entry);
  return entry;
}

async function isWebGpuAvailable(lowPower = false): Promise<boolean> {
  try {
    const nav = navigator as NavigatorWithGpu;
    if (!nav.gpu || typeof nav.gpu.requestAdapter !== "function") {
      return false;
    }
    const adapter = await nav.gpu.requestAdapter(
      lowPower ? { powerPreference: "low-power" } : undefined
    );
    return adapter !== null;
  } catch {
    return false;
  }
}

function applyWebGpuPowerPreferenceIfNeeded(lowPower: boolean): void {
  if (webGpuPowerPrefApplied) return;
  webGpuPowerPrefApplied = true;
  if (lowPower && ort.env.webgpu) {
    ort.env.webgpu.powerPreference = "low-power";
  }
}

async function safeReleaseSession(session: ort.InferenceSession | null): Promise<void> {
  if (!session) return;
  try {
    await session.release();
  } catch {
    // Best-effort cleanup
  }
}

function safeDisposeTensor(tensor: ort.Tensor | undefined): void {
  if (!tensor) return;
  try {
    const disposable = tensor as ort.Tensor & { dispose?: () => void };
    if (typeof disposable.dispose === "function") {
      disposable.dispose();
    }
  } catch {
    // Best-effort cleanup
  }
}

function createOrtSession(
  modelSource: string | Uint8Array,
  options: ort.InferenceSession.SessionOptions
): Promise<ort.InferenceSession> {
  return typeof modelSource === "string"
    ? ort.InferenceSession.create(modelSource, options)
    : ort.InferenceSession.create(modelSource, options);
}

async function createSessionWithFallback(
  modelSource: string | Uint8Array,
  preference: InferenceBackendPreference,
  label: string,
  webgpuLowPower = false
): Promise<{ session: ort.InferenceSession; backend: ActiveInferenceBackend }> {
  if (preference === "wasm") {
    const session = await createOrtSession(modelSource, { executionProviders: ["wasm"] });
    return { session, backend: "wasm" };
  }

  if (preference === "webgpu") {
    const hasGpu = await isWebGpuAvailable(webgpuLowPower);
    if (!hasGpu) {
      throw new Error(
        `WebGPU is unavailable for ${label}. Switch backend to Auto or WASM in Settings.`
      );
    }
    applyWebGpuPowerPreferenceIfNeeded(webgpuLowPower);
    const session = await createOrtSession(modelSource, { executionProviders: ["webgpu"] });
    return { session, backend: "webgpu" };
  }

  let webgpuError: unknown = null;
  if (await isWebGpuAvailable(webgpuLowPower)) {
    try {
      applyWebGpuPowerPreferenceIfNeeded(webgpuLowPower);
      const session = await createOrtSession(modelSource, { executionProviders: ["webgpu"] });
      return { session, backend: "webgpu" };
    } catch (err) {
      webgpuError = err;
      const errText = err instanceof Error ? err.message : String(err);
      console.warn(
        `[offscreen] WebGPU session creation failed for ${label}, falling back to WASM:`,
        err
      );
      if (
        errText.includes("initializeWebAssembly") ||
        errText.includes("initWasm") ||
        errText.includes(".wasm")
      ) {
        throw err;
      }
    }
  }

  try {
    const session = await createOrtSession(modelSource, { executionProviders: ["wasm"] });
    return { session, backend: "wasm" };
  } catch (wasmErr) {
    if (webgpuError) {
      const gMsg = webgpuError instanceof Error ? webgpuError.message : String(webgpuError);
      const wMsg = wasmErr instanceof Error ? wasmErr.message : String(wasmErr);
      throw new Error(`WebGPU failed (${gMsg}); WASM fallback failed (${wMsg})`);
    }
    throw wasmErr;
  }
}

async function loadBuiltinHeadMetadata(): Promise<void> {
  if (builtinMetaLoaded) return;
  builtinMetaLoaded = true;

  try {
    const metaResp = await fetch(chrome.runtime.getURL(MODEL_HEAD_META_PATH));
    if (metaResp.ok) {
      const meta = (await metaResp.json()) as {
        arch?: string;
        hz?: number;
        model_version?: string;
        best_report?: { sponsor_pr_auc?: number };
      };
      const prAuc = meta?.best_report?.sponsor_pr_auc;
      const verTag = meta?.model_version || "v1.2";
      if (typeof prAuc === "number" && Number.isFinite(prAuc)) {
        cachedBuiltinHeadName = `Built-in SponsorSkipperNet ${verTag} (PR-AUC ${(prAuc * 100).toFixed(1)}%)`;
      }
    }
  } catch {
    // Optional metadata file
  }

  if (cachedBuiltinHeadSize === 0) {
    try {
      const headResp = await fetch(chrome.runtime.getURL(MODEL_HEAD_PATH), { method: "HEAD" });
      if (headResp.ok) {
        const lenHeader = headResp.headers.get("content-length");
        const parsed = lenHeader ? Number.parseInt(lenHeader, 10) : 0;
        if (Number.isFinite(parsed) && parsed > 0) {
          cachedBuiltinHeadSize = parsed;
        }
      }
    } catch {
      // Optional size probe
    }
  }
}

async function resolveCurrentHeadInfo(): Promise<CustomHeadInfo> {
  const custom = await loadCustomSponsorHead().catch(() => null);
  if (custom && custom.bytes && custom.bytes.byteLength > 0) {
    headInfo = custom.info;
    return headInfo;
  }

  await loadBuiltinHeadMetadata();
  headInfo = {
    isCustom: false,
    name: cachedBuiltinHeadName,
    sizeBytes: cachedBuiltinHeadSize,
    updatedAt: 0,
  };
  return headInfo;
}

async function ensureCmvnLoaded(): Promise<CmvnStats> {
  if (cmvnStats) return cmvnStats;
  const url = chrome.runtime.getURL(MODEL_CMVN_PATH);
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to load CMVN stats ${MODEL_CMVN_PATH} (HTTP ${resp.status})`);
  }
  cmvnStats = parseCmvnJson((await resp.json()) as unknown);
  return cmvnStats;
}

async function ensureEncoderLoaded(
  preference: InferenceBackendPreference,
  webgpuLowPower = false
): Promise<ort.InferenceSession> {
  currentPreference = preference;
  if (encoderSession && encoderPreference === preference) {
    activeBackend = encoderBackend;
    return encoderSession;
  }

  await safeReleaseSession(encoderSession);
  encoderSession = null;
  encoderBackend = "unknown";
  encoderPreference = null;

  const url = chrome.runtime.getURL(MODEL_ENCODER_PATH);
  const probe = await fetch(url, { method: "HEAD" }).catch(() => null);
  if (!probe || !probe.ok) {
    throw new Error(
      `Missing local audio encoder ${MODEL_ENCODER_PATH}. Sync compressed ONNX weights into extension/public/models/ before scanning.`
    );
  }

  const created = await createSessionWithFallback(url, preference, "Audio Encoder", webgpuLowPower);
  encoderSession = created.session;
  encoderBackend = created.backend;
  encoderPreference = preference;
  activeBackend = created.backend;
  return encoderSession;
}

function validateSponsorHeadSession(session: ort.InferenceSession): boolean {
  const inputs = new Set(session.inputNames);
  const outputs = new Set(session.outputNames);
  const missingInputs = ["feats", "pos_feats", "mask"].filter((name) => !inputs.has(name));
  if (missingInputs.length > 0) {
    throw new Error(
      `Invalid SponsorSkipperNet ONNX model: missing inputs ${missingInputs.join(", ")} (found: ${session.inputNames.join(", ")})`
    );
  }
  if (!outputs.has("frame_probs")) {
    throw new Error(
      `Invalid SponsorSkipperNet ONNX model: missing frame_probs output (found: ${session.outputNames.join(", ")})`
    );
  }
  return inputs.has("acoustic_feats");
}

async function ensureHeadLoaded(
  preference: InferenceBackendPreference,
  webgpuLowPower = false
): Promise<ort.InferenceSession> {
  currentPreference = preference;
  if (headSession && headPreference === preference) {
    if (activeBackend === "unknown") {
      activeBackend = headBackend;
    }
    return headSession;
  }

  await safeReleaseSession(headSession);
  headSession = null;
  headBackend = "unknown";
  headPreference = null;
  headIsV2 = false;

  const customRecord = await loadCustomSponsorHead().catch(() => null);
  let modelBytes: Uint8Array;
  let nextInfo: CustomHeadInfo;

  if (customRecord && customRecord.bytes && customRecord.bytes.byteLength > 0) {
    modelBytes = new Uint8Array(customRecord.bytes);
    nextInfo = customRecord.info;
  } else {
    await loadBuiltinHeadMetadata();
    const url = chrome.runtime.getURL(MODEL_HEAD_PATH);
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(
        `Missing built-in SponsorSkipperNet head ${MODEL_HEAD_PATH} (HTTP ${resp.status}). Sync ONNX weights before scanning.`
      );
    }
    const buf = await resp.arrayBuffer();
    modelBytes = new Uint8Array(buf);
    cachedBuiltinHeadSize = modelBytes.byteLength;
    nextInfo = {
      isCustom: false,
      name: cachedBuiltinHeadName,
      sizeBytes: modelBytes.byteLength,
      updatedAt: 0,
    };
  }

  const created = await createSessionWithFallback(
    modelBytes,
    preference,
    "SponsorSkipperNet Head",
    webgpuLowPower
  );

  let isV2 = false;
  try {
    isV2 = validateSponsorHeadSession(created.session);
  } catch (err) {
    await safeReleaseSession(created.session);
    throw err;
  }

  headSession = created.session;
  headBackend = created.backend;
  headPreference = preference;
  headIsV2 = isV2;
  headInfo = nextInfo;
  if (activeBackend === "unknown" || encoderSession === null) {
    activeBackend = created.backend;
  }
  return headSession;
}

function resampleLinear(
  input: Float32Array,
  fromRate: number,
  toRate: number
): Float32Array {
  if (input.length === 0 || fromRate === toRate) return input;
  const ratio = fromRate / toRate;
  const outLength = Math.max(1, Math.round(input.length / ratio));
  const out = new Float32Array(outLength);
  const maxIdx = input.length - 1;

  for (let i = 0; i < outLength; i++) {
    const srcPos = i * ratio;
    const idx0 = Math.floor(srcPos);
    const idx1 = idx0 < maxIdx ? idx0 + 1 : maxIdx;
    const frac = srcPos - idx0;
    out[i] = input[idx0] * (1.0 - frac) + input[idx1] * frac;
  }
  return out;
}

async function decodeEncodedAudioToMono16k(audioBase64: string): Promise<Float32Array> {
  const bytes = base64ToUint8Array(audioBase64);
  const arrayBuffer = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(arrayBuffer).set(bytes);

  const audioCtx = new OfflineAudioContext(1, 1, FBANK_SAMPLE_RATE);
  const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);

  const channels: Float32Array[] = [];
  for (let c = 0; c < audioBuffer.numberOfChannels; c++) {
    channels.push(audioBuffer.getChannelData(c));
  }
  let mono = downmixToMono(channels);

  if (audioBuffer.sampleRate !== FBANK_SAMPLE_RATE) {
    mono = resampleLinear(mono, audioBuffer.sampleRate, FBANK_SAMPLE_RATE);
  }
  return mono;
}

function forwardBackwardFillRows(
  data: Float32Array,
  counts: Float32Array,
  numRows: number,
  rowDim: number
): void {
  for (let r = 1; r < numRows; r++) {
    if (counts[r] === 0 && counts[r - 1] > 0) {
      const prevOff = (r - 1) * rowDim;
      data.set(data.subarray(prevOff, prevOff + rowDim), r * rowDim);
      counts[r] = 1.0;
    }
  }
  for (let r = numRows - 2; r >= 0; r--) {
    if (counts[r] === 0 && counts[r + 1] > 0) {
      const nextOff = (r + 1) * rowDim;
      data.set(data.subarray(nextOff, nextOff + rowDim), r * rowDim);
      counts[r] = 1.0;
    }
  }
}

interface HeadWindowOutputs {
  frameProbs: Float32Array;
  boundaryProbs: Float32Array | null;
  offsetPreds: Float32Array | null;
  videoProbs: Float32Array | null;
}

async function runSingleWindowPass(
  session: ort.InferenceSession,
  isV2: boolean,
  feats: Float32Array,
  acoustic: Float32Array | null,
  numSteps: number,
  offsetSec: number,
  totalDuration: number,
  stepSec: number,
  signal: AbortSignal
): Promise<HeadWindowOutputs> {
  await checkBatteryPause(signal);
  const posFeats = buildPositionFeatures(numSteps, offsetSec, totalDuration, stepSec);
  const mask = new Float32Array(numSteps);
  mask.fill(1.0);

  const featsTensor = new ort.Tensor("float32", feats, [1, numSteps, SENSEVOICE_HIDDEN_DIM]);
  const posTensor = new ort.Tensor("float32", posFeats, [1, numSteps, POS_FEAT_DIM]);
  const maskTensor = new ort.Tensor("float32", mask, [1, numSteps]);
  let acousticTensor: ort.Tensor | undefined;

  const feeds: Record<string, ort.Tensor> = {
    feats: featsTensor,
    pos_feats: posTensor,
    mask: maskTensor,
  };
  if (isV2 && acoustic) {
    acousticTensor = new ort.Tensor("float32", acoustic, [1, numSteps, ACOUSTIC_FEAT_DIM]);
    feeds["acoustic_feats"] = acousticTensor;
  }

  let frameTensor: ort.Tensor | undefined;
  let boundaryTensor: ort.Tensor | undefined;
  let offsetTensor: ort.Tensor | undefined;
  let videoTensor: ort.Tensor | undefined;

  try {
    const outputs = await session.run(feeds);
    frameTensor = outputs["frame_probs"];
    boundaryTensor = outputs["boundary_probs"];
    offsetTensor = outputs["offset_preds"];
    videoTensor = outputs["video_probs"];
    await checkBatteryPause(signal);

    if (!frameTensor) {
      throw new Error("SponsorSkipperNet Head returned no frame_probs output");
    }

    return {
      frameProbs: new Float32Array(frameTensor.data as Float32Array),
      boundaryProbs: boundaryTensor
        ? new Float32Array(boundaryTensor.data as Float32Array)
        : null,
      offsetPreds: offsetTensor
        ? new Float32Array(offsetTensor.data as Float32Array)
        : null,
      videoProbs: videoTensor
        ? new Float32Array(videoTensor.data as Float32Array)
        : null,
    };
  } finally {
    safeDisposeTensor(featsTensor);
    safeDisposeTensor(acousticTensor);
    safeDisposeTensor(posTensor);
    safeDisposeTensor(maskTensor);
    safeDisposeTensor(frameTensor);
    safeDisposeTensor(boundaryTensor);
    safeDisposeTensor(offsetTensor);
    safeDisposeTensor(videoTensor);
  }
}

async function runSlidingWindowHead(
  session: ort.InferenceSession,
  isV2: boolean,
  feats: Float32Array,
  acoustic: Float32Array | null,
  numSteps: number,
  offsetSec: number,
  totalDuration: number,
  stepSec: number,
  signal: AbortSignal
): Promise<HeadWindowOutputs> {
  const maxWinSteps = Math.round(MAX_WINDOW_SEC / stepSec);
  if (numSteps <= maxWinSteps) {
    return runSingleWindowPass(
      session,
      isV2,
      feats,
      acoustic,
      numSteps,
      offsetSec,
      totalDuration,
      stepSec,
      signal
    );
  }

  const strideSteps = Math.max(1, Math.round(maxWinSteps * 0.75));
  const starts: number[] = [];
  let cur = 0;
  while (cur < numSteps) {
    if (cur + maxWinSteps >= numSteps) {
      starts.push(Math.max(0, numSteps - maxWinSteps));
      break;
    }
    starts.push(cur);
    cur += strideSteps;
  }

  const fpAcc = new Float32Array(numSteps * NUM_CLASSES);
  const bpAcc = new Float32Array(numSteps * NUM_CLASSES * 2);
  const offAcc = new Float32Array(numSteps * NUM_CLASSES * 2);
  const wAcc = new Float32Array(numSteps);
  const vpMax = new Float32Array(NUM_CLASSES);
  let sawBoundary = false;
  let sawOffset = false;
  let sawVideo = false;

  const fade = Math.max(1, Math.floor((maxWinSteps - strideSteps) / 2));

  for (let wIdx = 0; wIdx < starts.length; wIdx++) {
    const s0 = starts[wIdx];
    const s1 = Math.min(numSteps, s0 + maxWinSteps);
    const wLen = s1 - s0;

    const subFeats = feats.slice(s0 * SENSEVOICE_HIDDEN_DIM, s1 * SENSEVOICE_HIDDEN_DIM);
    const subAc =
      isV2 && acoustic
        ? acoustic.slice(s0 * ACOUSTIC_FEAT_DIM, s1 * ACOUSTIC_FEAT_DIM)
        : null;

    const out = await runSingleWindowPass(
      session,
      isV2,
      subFeats,
      subAc,
      wLen,
      offsetSec + s0 * stepSec,
      totalDuration,
      stepSec,
      signal
    );

    if (out.boundaryProbs) sawBoundary = true;
    if (out.offsetPreds) sawOffset = true;
    if (out.videoProbs) {
      sawVideo = true;
      for (let c = 0; c < NUM_CLASSES; c++) {
        if (out.videoProbs[c] > vpMax[c]) vpMax[c] = out.videoProbs[c];
      }
    }

    for (let i = 0; i < wLen; i++) {
      let w = 1.0;
      if (wIdx > 0 && i < fade) {
        w = 0.05 + (0.95 * i) / Math.max(1, fade - 1);
      } else if (wIdx < starts.length - 1 && i >= wLen - fade) {
        const tailPos = wLen - 1 - i;
        w = 0.05 + (0.95 * tailPos) / Math.max(1, fade - 1);
      }

      const gIdx = s0 + i;
      wAcc[gIdx] += w;
      const dstC = gIdx * NUM_CLASSES;
      const srcC = i * NUM_CLASSES;
      for (let c = 0; c < NUM_CLASSES; c++) {
        fpAcc[dstC + c] += out.frameProbs[srcC + c] * w;
      }

      if (out.boundaryProbs) {
        const dstB = dstC * 2;
        const srcB = srcC * 2;
        for (let k = 0; k < NUM_CLASSES * 2; k++) {
          bpAcc[dstB + k] += out.boundaryProbs[srcB + k] * w;
        }
      }
      if (out.offsetPreds) {
        const dstO = dstC * 2;
        const srcO = srcC * 2;
        for (let k = 0; k < NUM_CLASSES * 2; k++) {
          offAcc[dstO + k] += out.offsetPreds[srcO + k] * w;
        }
      }
    }
  }

  for (let i = 0; i < numSteps; i++) {
    const invW = 1.0 / Math.max(wAcc[i], 1e-6);
    const baseC = i * NUM_CLASSES;
    for (let c = 0; c < NUM_CLASSES; c++) {
      fpAcc[baseC + c] *= invW;
    }
    if (sawBoundary) {
      const baseB = baseC * 2;
      for (let k = 0; k < NUM_CLASSES * 2; k++) {
        bpAcc[baseB + k] *= invW;
      }
    }
    if (sawOffset) {
      const baseO = baseC * 2;
      for (let k = 0; k < NUM_CLASSES * 2; k++) {
        offAcc[baseO + k] *= invW;
      }
    }
  }

  return {
    frameProbs: fpAcc,
    boundaryProbs: sawBoundary ? bpAcc : null,
    offsetPreds: sawOffset ? offAcc : null,
    videoProbs: sawVideo ? vpMax : null,
  };
}

async function handleEncodeAudioBatch(
  msg: EncodeAudioBatchRequest,
  signal: AbortSignal,
  mediaSignal: AbortSignal
): Promise<EncodeAudioBatchResponse> {
  await checkBatteryPause(signal);
  if (mediaSignal.aborted) {
    return { ok: false, error: "Cancelled for cleared media" };
  }
  const t0 = performance.now();
  let totalCooldownMs = 0;

  let mono16k: Float32Array;
  if (msg.pcmFloat32Base64) {
    const raw = base64ToFloat32Array(msg.pcmFloat32Base64);
    const srcRate = msg.pcmSampleRate ?? FBANK_SAMPLE_RATE;
    mono16k =
      srcRate !== FBANK_SAMPLE_RATE
        ? resampleLinear(raw, srcRate, FBANK_SAMPLE_RATE)
        : raw;
  } else if (msg.audioBase64) {
    mono16k = await decodeEncodedAudioToMono16k(msg.audioBase64);
  } else {
    return { ok: false, error: "ENCODE_AUDIO_BATCH requires audioBase64 or pcmFloat32Base64" };
  }

  const decodedDurSec = mono16k.length / FBANK_SAMPLE_RATE;
  if (mono16k.length < FBANK_FRAME_LENGTH_SAMPLES) {
    return {
      ok: true,
      filledStartSec: msg.keepStartSec,
      filledEndSec: msg.keepStartSec,
      actualDurationSec: 0,
      activeBackend,
      elapsedMs: Math.round(performance.now() - t0),
    };
  }

  const decodeStartSec = Math.max(0, msg.decodeStartSec);
  const decodeEndSec = decodeStartSec + decodedDurSec;
  const effKeepStart = Math.max(decodeStartSec, msg.keepStartSec);
  const effKeepEnd =
    msg.keepEndSec !== null && Number.isFinite(msg.keepEndSec)
      ? Math.min(msg.keepEndSec, decodeEndSec)
      : decodeEndSec;

  if (effKeepEnd <= effKeepStart + 0.05) {
    return {
      ok: true,
      filledStartSec: effKeepStart,
      filledEndSec: effKeepStart,
      actualDurationSec: 0,
      activeBackend,
      elapsedMs: Math.round(performance.now() - t0),
    };
  }

  const cmvn = await ensureCmvnLoaded();
  await checkBatteryPause(signal);
  const session = await ensureEncoderLoaded(
    msg.backendPreference,
    msg.pacing?.webgpuLowPower === true
  );

  const subChunks = buildOverlappingSubChunkPlan(
    mono16k.length,
    FBANK_SAMPLE_RATE,
    decodeStartSec,
    effKeepStart,
    effKeepEnd
  );

  const keepStartBin = Math.max(0, Math.floor(effKeepStart * SPONSOR_V2_HZ));
  const keepEndBin = Math.max(keepStartBin + 1, Math.ceil(effKeepEnd * SPONSOR_V2_HZ));
  const localLen = keepEndBin - keepStartBin;

  const localFeats = new Float32Array(localLen * SENSEVOICE_HIDDEN_DIM);
  const localFeatCounts = new Float32Array(localLen);
  const localAcoustic = new Float32Array(localLen * ACOUSTIC_FEAT_DIM);
  const localAcCounts = new Float32Array(localLen);

  for (let chunkIdx = 0; chunkIdx < subChunks.length; chunkIdx++) {
    const chunk = subChunks[chunkIdx];
    await checkBatteryPause(signal);
    if (mediaSignal.aborted) {
      return { ok: false, error: "Cancelled for cleared media" };
    }
    const chunkT0 = performance.now();
    const subWav = mono16k.subarray(chunk.padStartSample, chunk.padEndSample);
    const fe = extractSenseVoiceFrontendWithFbank(subWav, cmvn);
    if (fe.numFrames <= 0) continue;

    computeAcousticBoundaryFeaturesSlice(
      subWav,
      fe.fbankData,
      fe.numFbankFrames,
      chunk.padStartSec,
      chunk.keepStartSec,
      chunk.keepEndSec,
      localAcoustic,
      localAcCounts,
      localLen,
      SPONSOR_V2_STEP_SEC,
      keepStartBin
    );

    const speechTensor = new ort.Tensor("float32", fe.feats, [1, fe.numFrames, fe.featDim]);
    const lengthsTensor = new ort.Tensor("int32", Int32Array.from([fe.numFrames]), [1]);

    let encTensor: ort.Tensor | undefined;
    try {
      const outputs = await session.run({
        speech: speechTensor,
        speech_lengths: lengthsTensor,
      });
      encTensor = outputs["encoder_out"] ?? outputs[session.outputNames[0]];
      await checkBatteryPause(signal);
      if (!encTensor) {
        throw new Error("Audio encoder returned empty output");
      }

      const encCopy = new Float32Array(encTensor.data as Float32Array);
      const dims = encTensor.dims;
      const outFrames = dims.length >= 2 ? Number(dims[1]) : fe.numFrames;
      const hiddenDim = dims.length >= 3 ? Number(dims[2]) : SENSEVOICE_HIDDEN_DIM;

      accumulateEncoderOutputToGrid(
        encCopy,
        outFrames,
        hiddenDim,
        chunk.padStartSec,
        chunk.keepStartSec,
        chunk.keepEndSec,
        localFeats,
        localFeatCounts,
        localLen,
        SPONSOR_V2_STEP_SEC,
        keepStartBin
      );
    } finally {
      safeDisposeTensor(speechTensor);
      safeDisposeTensor(lengthsTensor);
      safeDisposeTensor(encTensor);
    }

    // Cool down between 30s encoder sub-chunks to keep GPU/PSU average power low
    // without changing chunk sizes or model inputs.
    if (chunkIdx < subChunks.length - 1 && msg.pacing) {
      const chunkComputeMs = performance.now() - chunkT0;
      const chunkKeepSec = Math.max(0, chunk.keepEndSec - chunk.keepStartSec);
      const cooldownMs = computeChunkCooldownMs(chunkKeepSec, chunkComputeMs, msg.pacing);
      if (cooldownMs > 0) {
        const sleepStart = performance.now();
        await sleepCooldown(cooldownMs, signal, mediaSignal);
        totalCooldownMs += performance.now() - sleepStart;
        if (mediaSignal.aborted) {
          return { ok: false, error: "Cancelled for cleared media" };
        }
      }
    }
  }

  for (let i = 0; i < localLen; i++) {
    const c = localFeatCounts[i];
    if (c > 0) {
      const inv = 1.0 / c;
      const base = i * SENSEVOICE_HIDDEN_DIM;
      for (let d = 0; d < SENSEVOICE_HIDDEN_DIM; d++) {
        localFeats[base + d] *= inv;
      }
    }
  }
  forwardBackwardFillRows(localFeats, localFeatCounts, localLen, SENSEVOICE_HIDDEN_DIM);
  forwardBackwardFillRows(localAcoustic, localAcCounts, localLen, ACOUSTIC_FEAT_DIM);

  const requiredBins = Math.max(
    keepEndBin,
    Math.ceil(Math.max(msg.totalDuration, effKeepEnd) * SPONSOR_V2_HZ) + 8
  );
  const cache = getOrCreateMediaCache(msg.mediaKey, requiredBins);
  cache.feats4Hz.set(localFeats, keepStartBin * SENSEVOICE_HIDDEN_DIM);
  cache.acoustic4Hz.set(localAcoustic, keepStartBin * ACOUSTIC_FEAT_DIM);
  cache.filledMask4Hz.fill(1, keepStartBin, keepEndBin);

  return {
    ok: true,
    filledStartSec: keepStartBin * SPONSOR_V2_STEP_SEC,
    filledEndSec: keepEndBin * SPONSOR_V2_STEP_SEC,
    actualDurationSec: Math.max(0, effKeepEnd - effKeepStart),
    activeBackend: encoderBackend,
    elapsedMs: Math.max(0, Math.round(performance.now() - t0 - totalCooldownMs)),
  };
}

async function handlePredictSponsorHead(
  msg: PredictSponsorHeadRequest,
  signal: AbortSignal
): Promise<PredictSponsorHeadResponse> {
  await checkBatteryPause(signal);
  const t0 = performance.now();
  const cache = mediaFeatureCaches.get(msg.mediaKey);

  if (!cache || msg.islandEndSec <= msg.islandStartSec) {
    return {
      ok: true,
      segments: [],
      activeBackend,
      headArch: headIsV2 ? "v2" : "v1",
      elapsedMs: Math.round(performance.now() - t0),
    };
  }

  let b0 = Math.max(0, Math.floor(msg.islandStartSec * SPONSOR_V2_HZ));
  let b1 = Math.min(cache.capacityBins, Math.ceil(msg.islandEndSec * SPONSOR_V2_HZ));

  while (b0 < b1 && cache.filledMask4Hz[b0] === 0) b0++;
  while (b1 > b0 && cache.filledMask4Hz[b1 - 1] === 0) b1--;

  const t4 = b1 - b0;
  if (t4 <= 0) {
    return {
      ok: true,
      segments: [],
      activeBackend,
      headArch: headIsV2 ? "v2" : "v1",
      elapsedMs: Math.round(performance.now() - t0),
    };
  }

  const sliceFeats4Hz = cache.feats4Hz.slice(
    b0 * SENSEVOICE_HIDDEN_DIM,
    b1 * SENSEVOICE_HIDDEN_DIM
  );
  const sliceAcoustic4Hz = cache.acoustic4Hz.slice(
    b0 * ACOUSTIC_FEAT_DIM,
    b1 * ACOUSTIC_FEAT_DIM
  );
  const maskFloat = new Float32Array(t4);
  let hasGap = false;
  for (let i = 0; i < t4; i++) {
    const v = cache.filledMask4Hz[b0 + i];
    maskFloat[i] = v;
    if (v === 0) hasGap = true;
  }
  if (hasGap) {
    const maskCopy = new Float32Array(maskFloat);
    forwardBackwardFillRows(sliceFeats4Hz, maskFloat, t4, SENSEVOICE_HIDDEN_DIM);
    forwardBackwardFillRows(sliceAcoustic4Hz, maskCopy, t4, ACOUSTIC_FEAT_DIM);
  }

  const session = await ensureHeadLoaded(
    msg.backendPreference,
    msg.pacing?.webgpuLowPower === true
  );
  const offsetSec = b0 * SPONSOR_V2_STEP_SEC;

  let segments;
  if (headIsV2) {
    const out = await runSlidingWindowHead(
      session,
      true,
      sliceFeats4Hz,
      sliceAcoustic4Hz,
      t4,
      offsetSec,
      msg.totalDuration,
      SPONSOR_V2_STEP_SEC,
      signal
    );
    segments = decodeSegmentsFromProbs({
      frameProbs: out.frameProbs,
      numSeconds: t4,
      boundaryProbs: out.boundaryProbs,
      offsetPreds: out.offsetPreds,
      videoProbs: out.videoProbs,
      offsetSec,
      totalDuration: msg.totalDuration,
      stepSec: SPONSOR_V2_STEP_SEC,
      sponsorThreshold: msg.sponsorThreshold,
      otherThreshold: msg.otherThreshold,
    });
  } else {
    const pooled1Hz = downsample4HzTo1Hz(sliceFeats4Hz, t4, SENSEVOICE_HIDDEN_DIM);
    const out = await runSlidingWindowHead(
      session,
      false,
      pooled1Hz.feats1Hz,
      null,
      pooled1Hz.numSeconds,
      offsetSec,
      msg.totalDuration,
      1.0,
      signal
    );
    segments = decodeSegmentsFromProbs({
      frameProbs: out.frameProbs,
      numSeconds: pooled1Hz.numSeconds,
      boundaryProbs: out.boundaryProbs,
      videoProbs: out.videoProbs,
      offsetSec,
      totalDuration: msg.totalDuration,
      stepSec: 1.0,
      sponsorThreshold: msg.sponsorThreshold,
      otherThreshold: msg.otherThreshold,
    });
  }

  return {
    ok: true,
    segments,
    activeBackend: headBackend,
    headArch: headIsV2 ? "v2" : "v1",
    elapsedMs: Math.round(performance.now() - t0),
  };
}

function handleClearOffscreenVideoCache(
  msg: ClearOffscreenVideoCacheRequest
): { ok: boolean } {
  if (msg.mediaKey) {
    mediaFeatureCaches.delete(msg.mediaKey);
  } else {
    mediaFeatureCaches.clear();
  }
  return { ok: true };
}

async function handleGetModelInfo(): Promise<GetModelInfoResponse> {
  const info = await resolveCurrentHeadInfo();
  return {
    ok: true,
    activeBackend,
    encoderLoaded: encoderSession !== null,
    headLoaded: headSession !== null,
    headInfo: info,
  };
}

async function handleReloadSponsorHead(): Promise<ReloadSponsorHeadResponse> {
  await safeReleaseSession(headSession);
  headSession = null;
  headBackend = "unknown";
  headPreference = null;
  headIsV2 = false;

  await ensureHeadLoaded(currentPreference);
  return { ok: true, headInfo };
}

type OffscreenMessage =
  | SetBatteryPauseRequest
  | EncodeAudioBatchRequest
  | PredictSponsorHeadRequest
  | ClearOffscreenVideoCacheRequest
  | { type: "GET_MODEL_INFO"; target?: "offscreen" }
  | { type: "RELOAD_SPONSOR_HEAD"; target?: "offscreen" };

async function dispatchOffscreenMessage(msg: OffscreenMessage): Promise<unknown> {
  switch (msg.type) {
    case "SET_BATTERY_PAUSE":
      return setBatteryPause(msg.enabled);
    case "ENCODE_AUDIO_BATCH": {
      const signal = getBatteryWorkSignal();
      const mediaCtrl = getOrCreateMediaAbortController(msg.mediaKey);
      return enqueueInference(() => handleEncodeAudioBatch(msg, signal, mediaCtrl.signal));
    }
    case "PREDICT_SPONSOR_HEAD": {
      const signal = getBatteryWorkSignal();
      return enqueueInference(() => handlePredictSponsorHead(msg, signal));
    }
    case "CLEAR_OFFSCREEN_VIDEO_CACHE":
      cancelMediaCooldown(msg.mediaKey);
      return enqueueInference(async () => handleClearOffscreenVideoCache(msg));
    case "GET_MODEL_INFO":
      return handleGetModelInfo();
    case "RELOAD_SPONSOR_HEAD":
      return enqueueInference(() => handleReloadSponsorHead());
    default: {
      const unknownType = (msg as { type?: string }).type ?? "unknown";
      return { ok: false, error: `Unknown offscreen message type: ${unknownType}` };
    }
  }
}

export async function handleOffscreenRequest(
  message: unknown
): Promise<unknown> {
  return dispatchOffscreenMessage(message as OffscreenMessage);
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (
    !message ||
    typeof message !== "object" ||
    (message as { target?: unknown }).target !== "offscreen"
  ) {
    return false;
  }

  handleOffscreenRequest(message as OffscreenMessage)
    .then((response) => sendResponse(response))
    .catch((err) => {
      const errorMsg = err instanceof Error ? err.message : String(err);
      sendResponse({ ok: false, error: errorMsg });
    });

  return true;
});
