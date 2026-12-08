/**
 * SponsorSkipperNet — Generic HTML5 Content Orchestrator
 *
 * Works on any webpage containing standard `<video>` or `<audio>` elements:
 *   1. Discovers the active primary media element (handling SPA navigation & ShadowDOM).
 *   2. Restores local predictions cached by generic media fingerprint + model head version.
 *   3. Acquires audio via a 3-tier platform-neutral cascade with automatic upgrade:
 *        - Tier 1: Direct `<video src>`/`<audio src>` or passively observed network audio URL +
 *                  ISO BMFF `hdlr` ("soun") verification + Speculative Prefetcher
 *                  (Strategy A ISO BMFF `sidx` with ±1 overlap & playback-priority scheduling
 *                  or byte-range download, Strategy B sequential segment URL templates),
 *                  fetching from page context first (preserving standard Referer/Origin)
 *                  with multi-mirror failover and background fallback.
 *        - Tier 2: Passive MSE `SourceBuffer.appendBuffer` fMP4 audio capture (with streaming
 *                  box reassembly).
 *        - Tier 3: Non-destructive live `AudioContext.createMediaElementSource` PCM tap fallback
 *                  (activated only while playing so paused media is never muted).
 *   4. Feeds audio batches into the MV3 Offscreen WebGPU/WASM ONNX engine, stabilizes streaming
 *      segment predictions, renders native progress-bar overlays, and drives `SkipController`.
 */

import {
  computeChunkCooldownMs,
  computeContiguousLeadAhead,
  evaluateScanHoldState,
  resolveEffectiveBackendPreference,
  resolvePacingHint,
  type ScanHoldDecision,
} from "../core/compute-throttle";
import { formatTimeMMSS } from "../core/format";
import { LiveAudioCaptureSession, type LivePcmWindow } from "../core/live-audio-capture";
import {
  applyRangeToMediaUrl,
  assembleMseAudioWindow,
  buildCanonicalPageBase,
  buildGenericMediaKey,
  type CapturedMseFragment,
  deriveTrackSignature,
  GenericMediaSniffer,
  type RankedAudioCandidate,
  usesQueryRangeProtocol,
} from "../core/media-sniffer";
import {
  type ByteRangeSlice,
  detectSequentialUrlPattern,
  guessNextSegmentUrls,
  parseContentRangeHeader,
  parseSidxBox,
  planByteRangeExtrapolation,
  planSidxPrefetchBatches,
  SpeculativeBackoffController,
} from "../core/prefetch-guesser";
import { findPrimaryMediaElement } from "../core/progress-bar-finder";
import {
  getTotalScannedSeconds,
  mergeDiscoveredSegments,
  mergeTimeRanges,
  stabilizeStreamingSegments,
  subtractCoveredRanges,
} from "../core/scan-window";
import {
  isContainerDurationMismatch,
  isRetiredTrackRequestStale,
  type RetiredTrackEntry,
  selectDepartingTrackSignatures,
  shouldTreatReplaceStateAsBenign,
} from "../core/spa-navigation";
import { UrlChangeDebouncer, type UrlNavTrigger } from "../core/url-change-debouncer";
import {
  base64ToUint8Array,
  float32ArrayToBase64,
  inspectIsoBmffTracks,
  readFirstMoofTimestampSec,
  sliceFmp4ForDecoding,
  uint8ArrayToBase64,
} from "../core/wav";
import {
  assembleWebmClusters,
  extractWebmClusters,
  inspectWebmTracks,
  looksLikeWebmHeader,
  type ParsedWebmCues,
  parseWebmCues,
  planWebmCuesPrefetchBatches,
  sliceWebmForDecoding,
} from "../core/webm";
import { DEFAULT_SETTINGS } from "../shared/categories";
import { BATTERY_PAUSE_MESSAGE, MEDIA_HOOK_CHANNEL } from "../shared/messages";
import type {
  BatteryPauseChanged,
  BatteryPauseState,
  EncodeAudioBatchResponse,
  GetCachedSegmentsResponse,
  GetModelInfoResponse,
  PredictSponsorHeadResponse,
  PrefetchMediaResponse,
  SaveLocalScanResultResponse,
  TriggerContentActionRequest,
} from "../shared/messages";
import { isSiteEnabled } from "../shared/site-access";
import { loadSettings, saveSettings } from "../shared/storage";
import type {
  ActiveInferenceBackend,
  AnalysisPhase,
  AnalysisStatus,
  AudioAcquisitionMode,
  ExtensionSettings,
  MediaIdentity,
  SponsorSegment,
  TimeRange,
} from "../shared/types";
import { PlayerUI } from "./player-ui";
import { SkipController } from "./skip-controller";

const BATCH_DURATION_SEC = 60;
const MAX_SIDX_BATCH_BYTES = 8 * 1024 * 1024;
const BATCH_OVERLAP_FRAGMENTS = 1;
const MAX_ISLAND_BRIDGE_GAP_SEC = 2;
const MIN_STREAMING_ISLAND_SEC = 120; // Require >=2m context before mid-scan head predictions
const DIRECT_FETCH_MAX_BYTES = 24 * 1024 * 1024;
const SIMPLE_FULL_GET_MAX_BYTES = 16 * 1024 * 1024;
const SIDX_PROBE_BYTES = 65536;
const MAX_SIDX_BATCHES = 240;
const MAX_SIDX_HEADER_BYTES = 2 * 1024 * 1024;
const URL_CHANGE_DEBOUNCE_MS = 450;
const MAX_SLICE_RETRY_ATTEMPTS = 3;
const MAX_CONSECUTIVE_SLICE_FAILURES = 4;
const TIER1_GAP_RETRY_COOLDOWN_MS = 15_000;
const MAX_TIER1_GAP_RETRIES = 3;
const TIER1_AUTO_GAP_RETRY_DELAYS_MS = [5_000, 15_000, 30_000];

interface FetchedMediaBytes {
  ok: boolean;
  status: number;
  bytes?: Uint8Array;
  videoOnly?: boolean;
  /** True when the request used `?range=start-end` query delivery (which returns HTTP 200 for a partial slice). */
  usedQueryRange?: boolean;
  contentType: string;
  contentRange: string;
  contentLength: number;
  error?: string;
}

/**
 * Detect whether the video player is currently playing a platform-injected ad break
 * (e.g. YouTube pre-roll / mid-roll ads sharing the same `<video>` element).
 */
function isPlatformAdBreakActive(mediaEl: HTMLMediaElement | null): boolean {
  if (!mediaEl || !mediaEl.isConnected) return false;
  let cur: HTMLElement | null = mediaEl;
  for (let depth = 0; depth < 7 && cur && cur !== document.body; depth++) {
    const cls = cur.classList;
    if (
      cls.contains("ad-showing") ||
      cls.contains("ad-interrupting") ||
      cls.contains("vjs-ad-playing")
    ) {
      return true;
    }
    cur = cur.parentElement;
  }
  return false;
}

class FatalInferenceError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "FatalInferenceError";
  }
}

function isFatalModelErrorMessage(msg: string): boolean {
  return /Missing local audio encoder|Missing built-in SponsorSkipperNet|Failed to load CMVN|Invalid SponsorSkipperNet|WebGPU failed|WASM fallback failed|initializeWebAssembly|initWasm|ort-wasm/i.test(
    msg
  );
}

async function sendRuntimeMessage<T>(payload: unknown): Promise<T | null> {
  try {
    const response = await chrome.runtime.sendMessage(payload);
    return (response ?? null) as T | null;
  } catch {
    return null;
  }
}

function sleepAbortable(ms: number, signal: AbortSignal): Promise<void> {
  if (ms <= 0 || signal.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      resolve();
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

function isContainerVideoOnly(buf: ArrayBuffer): boolean {
  const bytes = new Uint8Array(buf);
  if (looksLikeWebmHeader(bytes)) {
    const wInfo = inspectWebmTracks(buf);
    return wInfo.hasTracks && !wInfo.hasAudio && wInfo.hasVideo;
  }
  const info = inspectIsoBmffTracks(buf);
  return info.hasMoov && !info.hasAudio && info.hasVideo;
}

function hasContainerTrackHeader(buf: ArrayBuffer): boolean {
  const bytes = new Uint8Array(buf);
  if (looksLikeWebmHeader(bytes)) {
    return inspectWebmTracks(buf).hasTracks;
  }
  return inspectIsoBmffTracks(buf).hasMoov;
}

async function readResponseBytesCapped(
  resp: Response,
  maxBytes: number,
  abortIfVideoOnly = false
): Promise<{ bytes: Uint8Array | null; videoOnly: boolean }> {
  if (!resp.body) {
    const buf = await resp.arrayBuffer();
    if (buf.byteLength === 0 || buf.byteLength > maxBytes) {
      return { bytes: null, videoOnly: false };
    }
    if (abortIfVideoOnly && isContainerVideoOnly(buf)) {
      return { bytes: null, videoOnly: true };
    }
    return { bytes: new Uint8Array(buf), videoOnly: false };
  }
  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  let inspectedHeader = false;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel().catch(() => undefined);
        return { bytes: null, videoOnly: false };
      }
      chunks.push(value);

      // Early ISO BMFF / WebM video-only abort: inspect after first >= 16 KB so we never
      // waste bandwidth downloading a video-only track on a full GET.
      if (abortIfVideoOnly && !inspectedHeader && total >= 16384) {
        const probeLen = Math.min(total, 65536);
        const head = new Uint8Array(probeLen);
        let p = 0;
        for (const c of chunks) {
          const take = Math.min(c.byteLength, probeLen - p);
          head.set(c.subarray(0, take), p);
          p += take;
          if (p >= probeLen) break;
        }
        if (hasContainerTrackHeader(head.buffer)) {
          inspectedHeader = true;
          if (isContainerVideoOnly(head.buffer)) {
            await reader.cancel().catch(() => undefined);
            return { bytes: null, videoOnly: true };
          }
        }
      }
    }
  } catch (err) {
    await reader.cancel().catch(() => undefined);
    throw err;
  }
  if (total === 0) return { bytes: null, videoOnly: false };
  if (chunks.length === 1) return { bytes: chunks[0], videoOnly: false };
  const merged = new Uint8Array(total);
  let pos = 0;
  for (const c of chunks) {
    merged.set(c, pos);
    pos += c.byteLength;
  }
  return { bytes: merged, videoOnly: false };
}

function createTimeoutSignal(
  parentSignal: AbortSignal,
  timeoutMs: number
): { signal: AbortSignal; cleanup: () => void; didTimeout: () => boolean } {
  const ctrl = new AbortController();
  let timedOut = false;
  const onParentAbort = () => ctrl.abort(parentSignal.reason);
  if (parentSignal.aborted) {
    ctrl.abort(parentSignal.reason);
  } else {
    parentSignal.addEventListener("abort", onParentAbort, { once: true });
  }
  const timer = window.setTimeout(() => {
    timedOut = true;
    ctrl.abort(new DOMException("Fetch timeout", "TimeoutError"));
  }, timeoutMs);
  return {
    signal: ctrl.signal,
    didTimeout: () => timedOut,
    cleanup: () => {
      window.clearTimeout(timer);
      parentSignal.removeEventListener("abort", onParentAbort);
    },
  };
}

/**
 * Fetch media bytes directly from the page context first so standard browser
 * Referer/Origin semantics match the player's own media requests.
 *
 * Protected by a per-request timeout so stalled CDN mirrors fail over cleanly.
 * If a `Range` request triggers a CORS preflight failure on an edge CDN node,
 * optionally retries as a CORS-safelisted simple `GET` (no `Range` header,
 * zero `OPTIONS` preflight, streaming cap + early video-only abort) before
 * falling back to the background service worker.
 */
async function fetchMediaBytes(
  url: string,
  options: {
    rangeHeader?: string;
    preferQueryRange?: boolean;
    maxBytes?: number;
    allowSimpleGetFallback?: boolean;
    abortIfVideoOnly?: boolean;
    timeoutMs?: number;
    signal: AbortSignal;
  }
): Promise<FetchedMediaBytes> {
  const maxBytes = options.maxBytes ?? DIRECT_FETCH_MAX_BYTES;
  const preferQueryRange = Boolean(options.preferQueryRange || usesQueryRangeProtocol(url));

  const tryDirectFetch = async (
    rangeHeader?: string
  ): Promise<{ result?: FetchedMediaBytes; networkError: boolean; timedOut: boolean }> => {
    const reqSpec = applyRangeToMediaUrl(url, rangeHeader, preferQueryRange);
    const usedQueryRange = Boolean(rangeHeader && !reqSpec.rangeHeader);
    const reqTimeoutMs = options.timeoutMs ?? (rangeHeader ? 12_000 : 25_000);
    const guard = createTimeoutSignal(options.signal, reqTimeoutMs);
    const fetchInit: RequestInit = {
      method: "GET",
      credentials: "omit",
      signal: guard.signal,
    };
    if (reqSpec.rangeHeader) {
      fetchInit.headers = { Range: reqSpec.rangeHeader };
    }

    try {
      const resp = await window.fetch(reqSpec.url, fetchInit);
      const contentType = resp.headers.get("content-type") ?? "";
      const contentRange = resp.headers.get("content-range") ?? "";
      const contentLengthRaw = resp.headers.get("content-length") ?? "";
      const contentLength = contentLengthRaw ? Number.parseInt(contentLengthRaw, 10) : 0;

      if (!resp.ok) {
        return {
          networkError: false,
          timedOut: false,
          result: {
            ok: false,
            status: resp.status,
            usedQueryRange,
            contentType,
            contentRange,
            contentLength,
            error: `HTTP ${resp.status}`,
          },
        };
      }

      if (contentLength > maxBytes) {
        return {
          networkError: false,
          timedOut: false,
          result: {
            ok: false,
            status: resp.status,
            usedQueryRange,
            contentType,
            contentRange,
            contentLength,
            error: `Response exceeds cap (${contentLength} > ${maxBytes})`,
          },
        };
      }

      const readRes = await readResponseBytesCapped(
        resp,
        maxBytes,
        Boolean(options.abortIfVideoOnly || !rangeHeader)
      );
      if (readRes.videoOnly) {
        return {
          networkError: false,
          timedOut: false,
          result: {
            ok: false,
            status: resp.status,
            videoOnly: true,
            usedQueryRange,
            contentType,
            contentRange,
            contentLength: 0,
            error: "Video-only track",
          },
        };
      }
      if (!readRes.bytes || readRes.bytes.byteLength === 0) {
        return {
          networkError: false,
          timedOut: false,
          result: {
            ok: false,
            status: resp.status,
            usedQueryRange,
            contentType,
            contentRange,
            contentLength: 0,
            error: "Empty or oversized response",
          },
        };
      }

      const contentEncoding = (resp.headers.get("content-encoding") ?? "").trim().toLowerCase();
      const hasIdentityEncoding = !contentEncoding || contentEncoding === "identity";
      if (hasIdentityEncoding && contentLength > 0 && readRes.bytes.byteLength < contentLength) {
        return {
          networkError: false,
          timedOut: false,
          result: {
            ok: false,
            status: resp.status,
            usedQueryRange,
            contentType,
            contentRange,
            contentLength: readRes.bytes.byteLength,
            error: `Truncated response (${readRes.bytes.byteLength} < ${contentLength})`,
          },
        };
      }

      return {
        networkError: false,
        timedOut: false,
        result: {
          ok: true,
          status: resp.status,
          bytes: readRes.bytes,
          usedQueryRange,
          contentType,
          contentRange,
          contentLength: readRes.bytes.byteLength,
        },
      };
    } catch (err) {
      if (options.signal.aborted) {
        throw err;
      }
      if (guard.didTimeout()) {
        return {
          networkError: false,
          timedOut: true,
          result: {
            ok: false,
            status: 408,
            usedQueryRange,
            contentType: "",
            contentRange: "",
            contentLength: 0,
            error: "Request timed out",
          },
        };
      }
      return { networkError: true, timedOut: false };
    } finally {
      guard.cleanup();
    }
  };

  const firstAttempt = await tryDirectFetch(options.rangeHeader);
  if (!firstAttempt.networkError && firstAttempt.result) {
    return firstAttempt.result;
  }

  // If Range header triggered a CORS preflight failure on an edge CDN node,
  // retry immediately as a CORS-safelisted simple GET (no custom headers -> zero OPTIONS preflight).
  if (options.rangeHeader && options.allowSimpleGetFallback) {
    const simpleAttempt = await tryDirectFetch(undefined);
    if (!simpleAttempt.networkError && simpleAttempt.result) {
      return simpleAttempt.result;
    }
  }

  // Fallback to background fetch when content-script CORS blocks a direct cross-origin media URL
  const bgSpec = applyRangeToMediaUrl(url, options.rangeHeader, preferQueryRange);
  const bgUsedQueryRange = Boolean(options.rangeHeader && !bgSpec.rangeHeader);
  const bgResp = await sendRuntimeMessage<PrefetchMediaResponse>({
    type: "PREFETCH_MEDIA",
    url: bgSpec.url,
    rangeHeader: bgSpec.rangeHeader,
    maxBytes,
  });
  if (bgResp?.ok && bgResp.dataBase64) {
    const bytes = base64ToUint8Array(bgResp.dataBase64);
    return {
      ok: true,
      status: bgResp.status,
      bytes,
      usedQueryRange: bgUsedQueryRange,
      contentType: bgResp.contentType ?? "",
      contentRange: bgResp.contentRange ?? "",
      contentLength: bytes.byteLength,
    };
  }
  return {
    ok: false,
    status: bgResp?.status ?? 0,
    usedQueryRange: bgUsedQueryRange,
    contentType: bgResp?.contentType ?? "",
    contentRange: bgResp?.contentRange ?? "",
    contentLength: bgResp?.contentLength ?? 0,
    error: bgResp?.error ?? "Network fetch failed",
  };
}

function pickNextBatchIndex<T extends { coreStartSec?: number; coreEndSec?: number; estimatedStartSec?: number; estimatedEndSec?: number }>(
  remaining: Set<number>,
  batches: T[],
  currentTime: number
): number | null {
  if (remaining.size === 0) return null;
  const t = Number.isFinite(currentTime) && currentTime >= 0 ? currentTime : 0;

  // 1. Prioritize the batch containing the active playhead
  for (const idx of remaining) {
    const b = batches[idx];
    const start = b.coreStartSec ?? b.estimatedStartSec ?? 0;
    const end = b.coreEndSec ?? b.estimatedEndSec ?? start + BATCH_DURATION_SEC;
    if (t >= start && t < end) {
      return idx;
    }
  }

  // 2. Scan continuously forward ahead of playback to EOF
  let bestForwardIdx: number | null = null;
  let bestForwardStart = Infinity;
  for (const idx of remaining) {
    const b = batches[idx];
    const start = b.coreStartSec ?? b.estimatedStartSec ?? 0;
    if (start >= t && start < bestForwardStart) {
      bestForwardStart = start;
      bestForwardIdx = idx;
    }
  }
  if (bestForwardIdx !== null) return bestForwardIdx;

  // 3. Wrap around and scan remaining earlier batches from 0 up to playhead
  let bestWrapIdx: number | null = null;
  let bestWrapStart = Infinity;
  for (const idx of remaining) {
    const b = batches[idx];
    const start = b.coreStartSec ?? b.estimatedStartSec ?? 0;
    if (start < bestWrapStart) {
      bestWrapStart = start;
      bestWrapIdx = idx;
    }
  }
  return bestWrapIdx;
}

function findContiguousIslandAround(
  mask: Uint8Array,
  seedStart: number,
  seedEnd: number
): { start: number; end: number } {
  let start = Math.max(0, Math.min(seedStart, mask.length));
  let end = Math.max(start, Math.min(seedEnd, mask.length));

  while (start > 0) {
    if (mask[start - 1] === 1) {
      start--;
      continue;
    }
    let bridged = false;
    for (let gap = 1; gap <= MAX_ISLAND_BRIDGE_GAP_SEC; gap++) {
      const probe = start - 1 - gap;
      if (probe >= 0 && mask[probe] === 1) {
        start = probe;
        bridged = true;
        break;
      }
    }
    if (!bridged) break;
  }

  while (end < mask.length) {
    if (mask[end] === 1) {
      end++;
      continue;
    }
    let bridged = false;
    for (let gap = 1; gap <= MAX_ISLAND_BRIDGE_GAP_SEC; gap++) {
      const probe = end + gap;
      if (probe < mask.length && mask[probe] === 1) {
        end = probe + 1;
        bridged = true;
        break;
      }
    }
    if (!bridged) break;
  }

  return { start, end };
}

function findAllContiguousIslands(mask: Uint8Array): Array<{ start: number; end: number }> {
  const islands: Array<{ start: number; end: number }> = [];
  let i = 0;
  while (i < mask.length) {
    if (mask[i] !== 1) {
      i++;
      continue;
    }
    const island = findContiguousIslandAround(mask, i, i + 1);
    islands.push(island);
    i = island.end;
  }
  return islands;
}

function isFullMediaCovered(scannedRanges: TimeRange[], duration: number): boolean {
  if (!Number.isFinite(duration) || duration <= 0) return false;
  if (duration <= 3) return getTotalScannedSeconds(scannedRanges) >= duration * 0.8;
  const missing = subtractCoveredRanges({ start: 0, end: duration }, scannedRanges, 3.0);
  if (missing.length === 0) return true;
  return getTotalScannedSeconds(scannedRanges) / duration >= 0.98;
}

function getCleanPageTitle(): string {
  return (document.title || window.location.hostname || "HTML5 Media").trim();
}

function formatBackendLabel(backend: ActiveInferenceBackend): string {
  if (backend === "webgpu") return "WebGPU";
  if (backend === "wasm") return "WASM";
  return "";
}

function bootstrap(): void {
  if (window.top !== window.self) {
    return;
  }
  const winFlag = window as unknown as { __ssnContentBootstrapped?: boolean };
  if (winFlag.__ssnContentBootstrapped) {
    return;
  }
  winFlag.__ssnContentBootstrapped = true;

  const pageHostname = window.location.hostname;
  let batteryPaused = false;
  let batteryPauseKnown = false;
  let initialBatteryPause: Promise<void> | undefined;
  const isEnabledForCurrentPage = (settings: ExtensionSettings): boolean =>
    settings.enabled && !batteryPaused && isSiteEnabled(pageHostname, settings.enabledSites);
  const toEffectiveSettings = (settings: ExtensionSettings): ExtensionSettings =>
    isEnabledForCurrentPage(settings) ? settings : { ...settings, enabled: false };
  const getDisabledReason = (settings: ExtensionSettings): string =>
    !isSiteEnabled(pageHostname, settings.enabledSites)
      ? `Disabled on ${pageHostname}`
      : "SponsorSkipperNet is paused";

  const sniffer = new GenericMediaSniffer();
  const backoff = new SpeculativeBackoffController();
  const ui = new PlayerUI();
  const skipController = new SkipController(
    ui,
    toEffectiveSettings(DEFAULT_SETTINGS),
    (seconds) => {
      void sendRuntimeMessage({ type: "RECORD_SKIPPED_TIME", seconds });
    },
    () => {
      currentSettings = { ...currentSettings, showSkipNotice: false };
      void saveSettings({ showSkipNotice: false }).catch(() => undefined);
    }
  );

  let generation = 0;
  let activeAbortController: AbortController | null = null;
  let settingsLoaded = false;
  let currentSettings: ExtensionSettings = DEFAULT_SETTINGS;
  let currentMedia: MediaIdentity | null = null;
  let currentMediaEl: HTMLMediaElement | null = null;
  let currentMediaKey = "";
  let currentPageBase = buildCanonicalPageBase(window.location.href);
  let currentPathname = window.location.pathname;
  let currentMediaDuration = 0;
  const retiredTrackSignatures = new Map<string, RetiredTrackEntry>();
  const retiredMseTrackIds = new Set<number>();
  const activeMediaUsedTracks = new Set<string>();
  const activeMediaMseIds = new Set<number>();
  let activeMediaBoundMseSeq = 0;
  let mediaEndedSinceActive = false;
  let mediaSwapBaseline: PreNavSnapshot | null = null;
  let mediaLifecycleEl: HTMLMediaElement | null = null;
  let mediaLifecycleAbort: AbortController | null = null;
  let staleSpaVideoSrc = "";
  let staleSpaDuration = 0;
  let staleSpaCurrentTime = 0;
  let pendingSpaPrevTracks = new Set<string>();
  let pendingSpaPrevMseIds = new Set<number>();
  let pendingSpaTransitionAtMs = 0;
  let pendingSpaPrevPageBase = "";
  let isInitializingMedia = false;
  let currentSegments: SponsorSegment[] = [];
  let scannedRanges: TimeRange[] = [];
  let currentPhase: AnalysisPhase = "idle";
  let currentMode: AudioAcquisitionMode = "idle";
  let activeBackend: ActiveInferenceBackend = "unknown";
  let videoElapsedMs = 0;
  let fromCache = false;
  let hasRecordedFirstScan = false;

  // Separate concurrency locks so MSE & Tier-1 upgrades never deadlock each other
  let isPrefetchRunning = false;
  let isMseFlushRunning = false;
  let mseFlushPending = false;
  let fatalErrorEncountered = false;
  let latestPlaybackTime = 0;
  let mseSourceCreatedSeq = 0;
  let staleSpaMseSourceSeq = 0;
  let wasAdBreakActive = false;
  let lastTier1AttemptAt = 0;
  let tier1GapRetries = 0;

  let filledMask: Uint8Array | null = null;
  let liveSession: LiveAudioCaptureSession | null = null;
  let pendingPlayListenerEl: HTMLMediaElement | null = null;
  let pendingPlayListenerFn: (() => void) | null = null;
  let mseFlushTimer: number | null = null;
  let upgradePrefetchTimer: number | null = null;
  let gapRetryTimer: number | null = null;
  let inPlaceSwapTimer: number | null = null;
  let mseEncodedFragStarts = new Set<number>();
  let activeMseTrackId: number | null = null;
  let mediaPollTimer: number | null = null;

  // Waiters notified immediately when the first network audio URL or MSE chunk arrives
  const streamArrivalWaiters = new Set<() => void>();

  function notifyStreamArrival(): void {
    for (const wake of Array.from(streamArrivalWaiters)) {
      wake();
    }
    streamArrivalWaiters.clear();
  }

  function waitForStreamSignal(timeoutMs: number, signal: AbortSignal): Promise<void> {
    if (timeoutMs <= 0 || signal.aborted) return Promise.resolve();
    return new Promise((resolve) => {
      const done = () => {
        window.clearTimeout(timer);
        signal.removeEventListener("abort", done);
        streamArrivalWaiters.delete(done);
        resolve();
      };
      const timer = window.setTimeout(done, timeoutMs);
      signal.addEventListener("abort", done, { once: true });
      streamArrivalWaiters.add(done);
    });
  }

  function waitForMediaMetadata(
    mediaEl: HTMLMediaElement,
    timeoutMs: number,
    signal: AbortSignal
  ): Promise<void> {
    if (
      signal.aborted ||
      (Number.isFinite(mediaEl.duration) && mediaEl.duration > 0) ||
      mediaEl.readyState >= 1
    ) {
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      const done = () => {
        window.clearTimeout(timer);
        signal.removeEventListener("abort", done);
        mediaEl.removeEventListener("loadedmetadata", done);
        mediaEl.removeEventListener("durationchange", done);
        resolve();
      };
      const timer = window.setTimeout(done, timeoutMs);
      signal.addEventListener("abort", done, { once: true });
      mediaEl.addEventListener("loadedmetadata", done, { once: true });
      mediaEl.addEventListener("durationchange", done, { once: true });
    });
  }

  function isStale(gen: number, signal: AbortSignal): boolean {
    return gen !== generation || signal.aborted;
  }

  function ensureFilledMaskCapacity(requiredSec: number): void {
    const needed = Math.max(1, Math.ceil(requiredSec));
    if (!filledMask) {
      filledMask = new Uint8Array(needed);
      return;
    }
    if (needed <= filledMask.length) return;
    const next = new Uint8Array(needed);
    next.set(filledMask, 0);
    filledMask = next;
  }

  function detachPendingPlayListener(): void {
    if (pendingPlayListenerEl && pendingPlayListenerFn) {
      pendingPlayListenerEl.removeEventListener("playing", pendingPlayListenerFn);
    }
    pendingPlayListenerEl = null;
    pendingPlayListenerFn = null;
  }

  function stopLiveCapture(): void {
    detachPendingPlayListener();
    if (liveSession) {
      liveSession.stop();
      liveSession = null;
    }
  }

  function clearMseFlushTimer(): void {
    if (mseFlushTimer !== null) {
      window.clearTimeout(mseFlushTimer);
      mseFlushTimer = null;
    }
  }

  function clearUpgradePrefetchTimer(): void {
    if (upgradePrefetchTimer !== null) {
      window.clearTimeout(upgradePrefetchTimer);
      upgradePrefetchTimer = null;
    }
  }

  function clearGapRetryTimer(): void {
    if (gapRetryTimer !== null) {
      window.clearTimeout(gapRetryTimer);
      gapRetryTimer = null;
    }
  }

  function clearInPlaceSwapTimer(): void {
    if (inPlaceSwapTimer !== null) {
      window.clearTimeout(inPlaceSwapTimer);
      inPlaceSwapTimer = null;
    }
  }

  function cancelActiveRun(): { gen: number; signal: AbortSignal } {
    generation += 1;
    activeAbortController?.abort();
    activeAbortController = new AbortController();
    stopLiveCapture();
    clearMseFlushTimer();
    clearUpgradePrefetchTimer();
    clearGapRetryTimer();
    clearInPlaceSwapTimer();
    skipController.setPlaybackMonitor(null);
    isPrefetchRunning = false;
    isMseFlushRunning = false;
    isInitializingMedia = false;
    return { gen: generation, signal: activeAbortController.signal };
  }

  function reportDisabled(settings: ExtensionSettings, clearResults = false): void {
    if (batteryPaused && settings.enabled && isSiteEnabled(pageHostname, settings.enabledSites)) {
      reportStatus({
        phase: "paused_on_battery",
        message: BATTERY_PAUSE_MESSAGE,
        acquisitionMode: "idle",
        activeBackend: "unknown",
        segments: [],
        scannedRanges: [],
        videoElapsedMs: 0,
      });
    } else {
      reportStatus({
        phase: "disabled",
        message: getDisabledReason(settings),
        ...(clearResults ? { segments: [], scannedRanges: [] } : {}),
      });
    }
  }

  function setBatteryPaused(paused: boolean): void {
    batteryPauseKnown = true;
    if (paused === batteryPaused) {
      // The service worker may have restarted and lost the tab's status.
      if (paused && currentPhase === "paused_on_battery") reportDisabled(currentSettings);
      return;
    }
    const wasEnabled = isEnabledForCurrentPage(currentSettings);
    batteryPaused = paused;
    if (paused && wasEnabled) {
      cancelActiveRun();
      skipController.setSettings(toEffectiveSettings(currentSettings));
      reportDisabled(currentSettings);
    } else if (!paused && settingsLoaded && isEnabledForCurrentPage(currentSettings)) {
      checkMediaPresence();
    }
  }

  async function loadInitialBatteryPause(settings: ExtensionSettings): Promise<void> {
    if (!settings.pauseOnBattery || batteryPauseKnown) return;
    initialBatteryPause ??= sendRuntimeMessage<BatteryPauseState>({ type: "GET_BATTERY_PAUSE" })
      .then((state) => {
        if (!batteryPauseKnown && state) setBatteryPaused(state.paused);
      });
    await initialBatteryPause;
  }

  interface PreNavSnapshot {
    tracks: Set<string>;
    mseIds: Set<number>;
    mseSeq: number;
    currentTime: number;
    videoSrc: string;
    duration: number;
    ended: boolean;
    timestampMs: number;
  }

  function captureCurrentNavSnapshot(): PreNavSnapshot {
    const activeSrc =
      currentMedia?.sourceUrl ||
      (currentMediaEl ? currentMediaEl.currentSrc || currentMediaEl.src || "" : "");
    return {
      tracks: new Set(sniffer.getObservedTrackSignatures()),
      mseIds: new Set(sniffer.getObservedMseTrackIds()),
      mseSeq: mseSourceCreatedSeq,
      currentTime:
        currentMediaEl && Number.isFinite(currentMediaEl.currentTime)
          ? currentMediaEl.currentTime
          : latestPlaybackTime,
      videoSrc: activeSrc,
      duration: currentMediaDuration,
      ended: Boolean(mediaEndedSinceActive || currentMediaEl?.ended),
      timestampMs: Date.now(),
    };
  }

  function detachMediaLifecycleListeners(): void {
    if (mediaLifecycleAbort) {
      mediaLifecycleAbort.abort();
      mediaLifecycleAbort = null;
    }
    mediaLifecycleEl = null;
  }

  function attachMediaLifecycleListeners(mediaEl: HTMLMediaElement): void {
    if (mediaLifecycleEl === mediaEl && mediaLifecycleAbort && !mediaLifecycleAbort.signal.aborted) {
      return;
    }
    detachMediaLifecycleListeners();
    mediaLifecycleEl = mediaEl;
    const ctrl = new AbortController();
    mediaLifecycleAbort = ctrl;

    mediaEl.addEventListener(
      "ended",
      () => {
        if (mediaEl !== currentMediaEl || !currentMediaKey) return;
        mediaEndedSinceActive = true;
        if (!mediaSwapBaseline) {
          mediaSwapBaseline = captureCurrentNavSnapshot();
        }
      },
      { signal: ctrl.signal }
    );

    mediaEl.addEventListener(
      "emptied",
      () => {
        if (mediaEl !== currentMediaEl || !currentMediaKey) return;
        if (isPlatformAdBreakActive(mediaEl)) return;
        if (!mediaSwapBaseline) {
          mediaSwapBaseline = captureCurrentNavSnapshot();
        }
        // Immediately suspend old video segments when the element empties so an incoming
        // continuous-playback video can never be skipped by the departing video's segments.
        skipController.setNavigationSuspended(true);
      },
      { signal: ctrl.signal }
    );

    mediaEl.addEventListener(
      "loadstart",
      () => {
        if (mediaEl !== currentMediaEl || !currentMediaKey) return;
        if (isPlatformAdBreakActive(mediaEl)) return;
        const nextSrc = mediaEl.currentSrc || mediaEl.src || "";
        const prevSrc = currentMedia?.sourceUrl ?? "";
        if (prevSrc && nextSrc && nextSrc !== prevSrc) {
          if (!mediaSwapBaseline) {
            mediaSwapBaseline = captureCurrentNavSnapshot();
          }
          skipController.setNavigationSuspended(true);
        }
      },
      { signal: ctrl.signal }
    );

    mediaEl.addEventListener(
      "loadedmetadata",
      () => {
        if (mediaEl !== currentMediaEl || !currentMediaKey) return;
        if (isPlatformAdBreakActive(mediaEl)) return;
        if (urlChangeDebouncer.hasPending() || isInitializingMedia) return;

        const nextPageBase = buildCanonicalPageBase(window.location.href);
        const durNow = Number.isFinite(mediaEl.duration) && mediaEl.duration > 0 ? mediaEl.duration : 0;
        const majorDurJump =
          durNow > 5 && currentMediaDuration > 5 && Math.abs(durNow - currentMediaDuration) > 3.5;
        const nextSrc = mediaEl.currentSrc || mediaEl.src || "";
        const prevSrc = currentMedia?.sourceUrl ?? "";
        const blobChangedAfterEnd =
          Boolean(nextSrc && prevSrc && nextSrc !== prevSrc) &&
          (mediaEndedSinceActive ||
            (latestPlaybackTime > 10 &&
              mediaEl.currentTime < 2 &&
              mseSourceCreatedSeq > activeMediaBoundMseSeq));

        if (nextPageBase !== currentPageBase) {
          clearInPlaceSwapTimer();
          checkMediaPresence();
        } else if (majorDurJump || blobChangedAfterEnd) {
          // Wait briefly for an imminent SPA history.pushState before treating this as a
          // same-URL in-place playlist switch so we never start a duplicate scan under the old URL.
          clearInPlaceSwapTimer();
          inPlaceSwapTimer = window.setTimeout(() => {
            inPlaceSwapTimer = null;
            if (urlChangeDebouncer.hasPending() || isInitializingMedia) return;
            checkMediaPresence();
          }, 350);
        } else {
          // Benign same-video reload (e.g. quality switch): update sourceUrl and re-arm skipping.
          clearInPlaceSwapTimer();
          if (currentMedia && nextSrc && nextSrc !== currentMedia.sourceUrl) {
            currentMedia = { ...currentMedia, sourceUrl: nextSrc };
          }
          mediaSwapBaseline = null;
          skipController.setNavigationSuspended(false);
        }
      },
      { signal: ctrl.signal }
    );
  }

  function recordRetiredTrack(signature: string, retiredAtMs: number, ownerPageBase: string): void {
    retiredTrackSignatures.delete(signature);
    retiredTrackSignatures.set(signature, { retiredAtMs, ownerPageBase });
    if (retiredTrackSignatures.size > 128) {
      const oldest = retiredTrackSignatures.keys().next().value;
      if (oldest !== undefined) retiredTrackSignatures.delete(oldest);
    }
  }

  function unretireTracksForPage(pageBase: string): void {
    if (!pageBase) return;
    for (const [sig, entry] of Array.from(retiredTrackSignatures.entries())) {
      if (entry.ownerPageBase === pageBase) {
        retiredTrackSignatures.delete(sig);
      }
    }
  }

  function retireDepartingMediaTracks(params: {
    departingTracks: ReadonlySet<string>;
    departingMseIds: ReadonlySet<number>;
    prevPageBase: string;
    nextPageBase: string;
    transitionAtMs: number;
    permanentlyRetireMseIds: boolean;
  }): void {
    unretireTracksForPage(params.nextPageBase);

    if (params.departingTracks.size > 0) {
      sniffer.removeTrackSignatures(params.departingTracks);
      for (const sig of params.departingTracks) {
        recordRetiredTrack(sig, params.transitionAtMs, params.prevPageBase);
      }
    }

    if (params.departingMseIds.size > 0) {
      const curIds = sniffer.getObservedMseTrackIds();
      const hasNewerMseTrack = curIds.some((id) => !params.departingMseIds.has(id));
      if (params.permanentlyRetireMseIds || hasNewerMseTrack) {
        sniffer.removeMseTracks(params.departingMseIds);
        for (const id of params.departingMseIds) {
          retiredMseTrackIds.add(id);
        }
      } else {
        for (const id of params.departingMseIds) {
          sniffer.clearMseTrackFragments(id);
        }
      }
    }
  }

  function resetMediaState(clearOffscreenKey?: string): void {
    const keyToClear = clearOffscreenKey ?? currentMediaKey;
    if (keyToClear) {
      void sendRuntimeMessage({
        type: "CLEAR_OFFSCREEN_VIDEO_CACHE",
        mediaKey: keyToClear,
      });
    }
    filledMask = null;
    scannedRanges = [];
    currentSegments = [];
    videoElapsedMs = 0;
    fromCache = false;
    hasRecordedFirstScan = false;
    fatalErrorEncountered = false;
    currentMode = "idle";
    mseEncodedFragStarts = new Set<number>();
    activeMseTrackId = null;
    activeMediaUsedTracks.clear();
    activeMediaMseIds.clear();
    mediaEndedSinceActive = false;
    lastTier1AttemptAt = 0;
    tier1GapRetries = 0;
    backoff.reset();
  }

  function getEffectiveDuration(): number {
    if (currentMediaEl && Number.isFinite(currentMediaEl.duration) && currentMediaEl.duration > 0) {
      const liveSrc = currentMediaEl.currentSrc || currentMediaEl.src || "";
      const srcSwapped = Boolean(
        currentMedia?.sourceUrl && liveSrc && liveSrc !== currentMedia.sourceUrl
      );
      const majorDurJump =
        currentMediaDuration > 5 && Math.abs(currentMediaEl.duration - currentMediaDuration) > 3.5;
      // Never overwrite the bound video's duration with a newly swapped video's duration
      // before the SPA transition completes.
      if (!srcSwapped && !majorDurJump) {
        if (currentMedia && Math.abs(currentMedia.duration - currentMediaEl.duration) > 0.5) {
          currentMedia = { ...currentMedia, duration: currentMediaEl.duration };
        }
        currentMediaDuration = currentMediaEl.duration;
        return currentMediaEl.duration;
      }
    }
    return currentMedia?.duration ?? currentMediaDuration;
  }

  function getCurrentPlayhead(): number {
    if (currentMediaEl && Number.isFinite(currentMediaEl.currentTime) && currentMediaEl.currentTime >= 0) {
      if (staleSpaCurrentTime > 5) {
        if (
          currentMediaEl.readyState < 2 &&
          Math.abs(currentMediaEl.currentTime - staleSpaCurrentTime) < 1.5
        ) {
          return 0;
        }
        staleSpaCurrentTime = 0;
      }
      return currentMediaEl.currentTime;
    }
    return latestPlaybackTime;
  }

  function getCurrentPlaybackRate(): number {
    const rate = currentMediaEl?.playbackRate;
    return typeof rate === "number" && Number.isFinite(rate) && rate > 0 ? rate : 1;
  }

  function isCurrentMediaPaused(): boolean {
    return Boolean(currentMediaEl && currentMediaEl.paused && !currentMediaEl.ended);
  }

  const scanControlWakeups = new Set<() => void>();
  let lastSliceEncodeElapsedMs = 0;
  let lastSliceEncodeAudioSec = 0;

  function notifyScanControlChange(): void {
    for (const fn of Array.from(scanControlWakeups)) {
      fn();
    }
  }

  function getEffectiveBackendPreference() {
    return resolveEffectiveBackendPreference(currentSettings);
  }

  function getCurrentPacingHint(durationOverride?: number) {
    const dur =
      durationOverride && Number.isFinite(durationOverride) && durationOverride > 0
        ? durationOverride
        : getEffectiveDuration();
    const { leadAheadSec } = computeContiguousLeadAhead(scannedRanges, getCurrentPlayhead(), dur);
    return resolvePacingHint(currentSettings, getCurrentPlaybackRate(), leadAheadSec);
  }

  function formatThrottleLabel(): string {
    switch (currentSettings.computeThrottleMode) {
      case "quiet":
        return "Quiet";
      case "eco":
        return "Eco";
      case "custom":
        return "Custom";
      default:
        return "";
    }
  }

  function computeScanProgress(duration: number): number {
    if (!Number.isFinite(duration) || duration <= 0) return 0;
    return Math.max(
      0,
      Math.min(100, Math.round((getTotalScannedSeconds(scannedRanges) / duration) * 100))
    );
  }

  function buildScanningMessage(duration: number): string {
    const pct = computeScanProgress(duration);
    const backend = formatBackendLabel(activeBackend);
    const throttle = formatThrottleLabel();
    const parts = [pct > 0 ? `${pct}%` : "", backend, throttle].filter(Boolean);
    return parts.length > 0 ? `Scanning locally (${parts.join(" · ")})...` : "Scanning locally...";
  }

  function buildBufferedMessage(decision: ScanHoldDecision): string {
    if (decision.reason === "video_paused") {
      const mins = Math.max(1, Math.round(decision.leadAheadSec / 60));
      return decision.leadAheadSec >= 60
        ? `Paused while video is paused (${mins}m buffered)`
        : "Paused while video is paused";
    }
    const mins = Math.max(1, Math.round(decision.leadAheadSec / 60));
    const throttle = formatThrottleLabel();
    return throttle
      ? `Buffered ${mins}m ahead (${throttle}) · waiting for playback`
      : `Buffered ${mins}m ahead · waiting for playback`;
  }

  function waitForScanEvent(ms: number, signal: AbortSignal): Promise<void> {
    if (ms <= 0 || signal.aborted) return Promise.resolve();
    return new Promise<void>((resolve) => {
      const el = currentMediaEl;
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        window.clearTimeout(timer);
        signal.removeEventListener("abort", finish);
        scanControlWakeups.delete(finish);
        if (el) {
          el.removeEventListener("play", finish);
          el.removeEventListener("seeked", finish);
          el.removeEventListener("ratechange", finish);
          el.removeEventListener("ended", finish);
        }
        resolve();
      };
      const timer = window.setTimeout(finish, ms);
      signal.addEventListener("abort", finish, { once: true });
      scanControlWakeups.add(finish);
      if (el) {
        el.addEventListener("play", finish, { once: true });
        el.addEventListener("seeked", finish, { once: true });
        el.addEventListener("ratechange", finish, { once: true });
        el.addEventListener("ended", finish, { once: true });
      }
    });
  }

  async function coolDownBetweenBatches(
    gen: number,
    signal: AbortSignal,
    duration: number
  ): Promise<void> {
    if (isStale(gen, signal) || lastSliceEncodeAudioSec <= 0) return;
    const pacing = getCurrentPacingHint(duration);
    // In a 60s batch (2x 30s sub-chunks), the first sub-chunk already cooled down inside offscreen.
    // Apply pacing for the trailing sub-chunk before launching the next batch.
    const trailingAudioSec = Math.min(30, lastSliceEncodeAudioSec);
    const trailingComputeMs =
      lastSliceEncodeAudioSec > 36 ? lastSliceEncodeElapsedMs * 0.5 : lastSliceEncodeElapsedMs;
    const cooldownMs = computeChunkCooldownMs(trailingAudioSec, trailingComputeMs, pacing);
    if (cooldownMs <= 0) return;
    await waitForScanEvent(cooldownMs, signal);
  }

  async function flushPendingHeadPrediction(
    gen: number,
    signal: AbortSignal,
    duration: number
  ): Promise<void> {
    if (isStale(gen, signal) || !currentMedia || !currentMediaKey || !filledMask) return;
    const targetMediaKey = currentMediaKey;
    const playheadIdx = Math.max(0, Math.min(filledMask.length - 1, Math.floor(getCurrentPlayhead())));
    let island = findContiguousIslandAround(filledMask, playheadIdx, playheadIdx + 1);
    if (island.end <= island.start) {
      const islands = findAllContiguousIslands(filledMask);
      if (islands.length === 0) return;
      island = islands[islands.length - 1];
    }
    const liveDur = Math.max(duration, getEffectiveDuration(), island.end);
    const islandSpan = Math.max(0, island.end - island.start);
    const hasUnfinishedFrontier =
      island.start > 5 || (liveDur > 0 && island.end < liveDur - 5);
    if (hasUnfinishedFrontier && islandSpan < MIN_STREAMING_ISLAND_SEC) return;

    const predResp = await sendRuntimeMessage<PredictSponsorHeadResponse>({
      type: "PREDICT_SPONSOR_HEAD",
      mediaKey: targetMediaKey,
      islandStartSec: island.start,
      islandEndSec: island.end,
      totalDuration: liveDur,
      sponsorThreshold: currentSettings.sponsorThreshold,
      otherThreshold: currentSettings.otherThreshold,
      backendPreference: getEffectiveBackendPreference(),
      pacing: getCurrentPacingHint(liveDur),
    });
    if (isStale(gen, signal) || currentMediaKey !== targetMediaKey || !predResp?.ok) return;
    if (predResp.activeBackend && predResp.activeBackend !== "unknown") {
      activeBackend = predResp.activeBackend;
    }
    currentSegments = stabilizeStreamingSegments({
      existing: currentSegments,
      incoming: predResp.segments ?? [],
      islandStart: island.start,
      islandEnd: island.end,
      totalDuration: liveDur,
      isFinalPass: false,
    });
    skipController.setSegments(currentSegments, liveDur, scannedRanges);
    await sendRuntimeMessage<SaveLocalScanResultResponse>({
      type: "SAVE_LOCAL_SCAN_RESULT",
      media: { ...currentMedia, duration: liveDur },
      segments: currentSegments,
      scannedRanges,
      addedElapsedMs: Math.round(predResp.elapsedMs ?? 0),
      addedAudioSec: 0,
      isFirstScanForVideo: false,
    });
  }

  function buildReadyMessage(duration: number, cachedFlag: boolean): string {
    const totalScanned = getTotalScannedSeconds(scannedRanges);
    const segCount = currentSegments.length;
    const partial = duration > 0 && !isFullMediaCovered(scannedRanges, duration);
    if (partial) {
      return segCount > 0
        ? `Scanned ${formatTimeMMSS(totalScanned)} / ${formatTimeMMSS(duration)} · ${segCount} segment${segCount === 1 ? "" : "s"}`
        : `Scanned ${formatTimeMMSS(totalScanned)} / ${formatTimeMMSS(duration)} · No sponsors yet`;
    }
    const prefix = cachedFlag ? "Cached locally" : "Full scan complete";
    return segCount > 0
      ? `${prefix} · ${segCount} segment${segCount === 1 ? "" : "s"}`
      : `${prefix} · No sponsors detected`;
  }

  function reportStatus(
    patch: Partial<AnalysisStatus> & { phase: AnalysisPhase; message: string }
  ): void {
    currentPhase = patch.phase;
    const duration = getEffectiveDuration();
    const status: AnalysisStatus = {
      mediaKey: currentMediaKey,
      hostname: currentMedia?.hostname ?? window.location.hostname,
      title: currentMedia?.title ?? getCleanPageTitle(),
      duration: duration > 0 ? duration : undefined,
      acquisitionMode: currentMode,
      activeBackend,
      segments: currentSegments,
      scannedRanges,
      fromCache,
      videoElapsedMs,
      ...patch,
      updatedAt: Date.now(),
    };
    void sendRuntimeMessage({ type: "REPORT_STATUS", status });
  }

  function reportFatalInferenceError(msg: string): void {
    fatalErrorEncountered = true;
    stopLiveCapture();
    clearMseFlushTimer();
    clearUpgradePrefetchTimer();
    clearGapRetryTimer();
    isPrefetchRunning = false;
    isMseFlushRunning = false;
    reportStatus({
      phase: "error",
      message: "Local model unavailable",
      error: msg,
    });
  }

  async function encodeAndPredictSlice(params: {
    gen: number;
    signal: AbortSignal;
    audioBase64?: string;
    pcmFloat32Base64?: string;
    pcmSampleRate?: number;
    decodeStartSec: number;
    keepStartSec: number;
    keepEndSec: number | null;
    isFinalPass: boolean;
    runHeadPredict?: boolean;
  }): Promise<boolean> {
    if (isStale(params.gen, params.signal) || !currentMedia || !currentMediaKey) return false;
    const targetMediaKey = currentMediaKey;
    const isMediaStillCurrent = (): boolean =>
      !isStale(params.gen, params.signal) && Boolean(currentMedia) && currentMediaKey === targetMediaKey;
    const totalDuration = Math.max(getEffectiveDuration(), params.keepStartSec + 1);

    const effectiveBackendPref = getEffectiveBackendPreference();
    const pacingHint = getCurrentPacingHint(totalDuration);
    const encPayload = {
      type: "ENCODE_AUDIO_BATCH",
      mediaKey: targetMediaKey,
      audioBase64: params.audioBase64,
      pcmFloat32Base64: params.pcmFloat32Base64,
      pcmSampleRate: params.pcmSampleRate,
      decodeStartSec: params.decodeStartSec,
      keepStartSec: params.keepStartSec,
      keepEndSec: params.keepEndSec,
      totalDuration,
      backendPreference: effectiveBackendPref,
      pacing: pacingHint,
    };
    let encResp = await sendRuntimeMessage<EncodeAudioBatchResponse>(encPayload);
    if (!isMediaStillCurrent()) return false;
    // Retry once if the MV3 service worker / offscreen IPC port briefly dropped
    if (!encResp) {
      await sleepAbortable(400, params.signal);
      if (!isMediaStillCurrent()) return false;
      encResp = await sendRuntimeMessage<EncodeAudioBatchResponse>(encPayload);
      if (!isMediaStillCurrent()) return false;
    }
    if (!encResp?.ok) {
      const errMsg = encResp?.error || "Local audio encoding failed";
      if (isFatalModelErrorMessage(errMsg)) {
        throw new FatalInferenceError(errMsg);
      }
      throw new Error(errMsg);
    }

    if (encResp.activeBackend && encResp.activeBackend !== "unknown") {
      activeBackend = encResp.activeBackend;
    }

    const filledStart = encResp.filledStartSec ?? params.keepStartSec;
    const filledEnd = encResp.filledEndSec ?? filledStart;
    const startIdx = Math.max(0, Math.floor(filledStart));
    const endIdx = Math.max(startIdx, Math.ceil(filledEnd));
    let predElapsed = 0;

    if (endIdx > startIdx) {
      ensureFilledMaskCapacity(endIdx + 2);
      filledMask!.fill(1, startIdx, endIdx);

      const island = findContiguousIslandAround(filledMask!, startIdx, endIdx);
      const liveDur = Math.max(totalDuration, getEffectiveDuration(), filledEnd);
      const islandSpan = Math.max(0, island.end - island.start);
      const hasUnfinishedFrontier =
        island.start > 5 || (liveDur > 0 && island.end < liveDur - 5);
      const hasEnoughContext =
        params.isFinalPass || !hasUnfinishedFrontier || islandSpan >= MIN_STREAMING_ISLAND_SEC;

      if (params.runHeadPredict !== false && hasEnoughContext) {
        const predResp = await sendRuntimeMessage<PredictSponsorHeadResponse>({
          type: "PREDICT_SPONSOR_HEAD",
          mediaKey: targetMediaKey,
          islandStartSec: island.start,
          islandEndSec: island.end,
          totalDuration: liveDur,
          sponsorThreshold: currentSettings.sponsorThreshold,
          otherThreshold: currentSettings.otherThreshold,
          backendPreference: effectiveBackendPref,
          pacing: pacingHint,
        });
        if (!isMediaStillCurrent()) return false;
        if (!predResp?.ok) {
          const errMsg = predResp?.error || "Local SponsorSkipperNet prediction failed";
          if (isFatalModelErrorMessage(errMsg)) {
            throw new FatalInferenceError(errMsg);
          }
        } else {
          if (predResp.activeBackend && predResp.activeBackend !== "unknown") {
            activeBackend = predResp.activeBackend;
          }
          predElapsed = predResp.elapsedMs ?? 0;
          currentSegments = stabilizeStreamingSegments({
            existing: currentSegments,
            incoming: predResp.segments ?? [],
            islandStart: island.start,
            islandEnd: island.end,
            totalDuration: liveDur,
            isFinalPass: params.isFinalPass,
          });
        }
      }
    }

    const liveDur = Math.max(totalDuration, getEffectiveDuration(), filledEnd);
    const clampDur = liveDur > 0 ? liveDur : Infinity;
    if (filledEnd > filledStart + 0.2) {
      scannedRanges = mergeTimeRanges(
        [...scannedRanges, { start: filledStart, end: filledEnd }],
        clampDur
      );
    }

    const addedMs = Math.round((encResp.elapsedMs ?? 0) + predElapsed);
    const addedSec = encResp.actualDurationSec ?? Math.max(0, filledEnd - filledStart);
    lastSliceEncodeElapsedMs = Math.max(0, Math.round(encResp.elapsedMs ?? 0));
    lastSliceEncodeAudioSec = Math.max(0, addedSec);

    const saveResp = await sendRuntimeMessage<SaveLocalScanResultResponse>({
      type: "SAVE_LOCAL_SCAN_RESULT",
      media: { ...currentMedia!, duration: liveDur },
      segments: currentSegments,
      scannedRanges,
      addedElapsedMs: addedMs,
      addedAudioSec: addedSec,
      isFirstScanForVideo: !hasRecordedFirstScan,
    });
    if (!isMediaStillCurrent()) return false;

    hasRecordedFirstScan = true;
    if (saveResp?.ok) {
      currentSegments = saveResp.segments;
      scannedRanges = mergeTimeRanges(saveResp.scannedRanges, clampDur);
      videoElapsedMs = saveResp.videoElapsedMs;
    } else {
      videoElapsedMs += addedMs;
    }

    skipController.setSegments(currentSegments, liveDur, scannedRanges);
    return true;
  }

  async function processFmp4Buffer(
    audioBuf: ArrayBuffer,
    gen: number,
    signal: AbortSignal,
    overrideKeepStartSec?: number,
    isPartialStream = false
  ): Promise<void> {
    const isWebm = looksLikeWebmHeader(new Uint8Array(audioBuf));
    const rawBatches = isWebm
      ? sliceWebmForDecoding(audioBuf, BATCH_DURATION_SEC, BATCH_OVERLAP_FRAGMENTS)
      : sliceFmp4ForDecoding(audioBuf, BATCH_DURATION_SEC, BATCH_OVERLAP_FRAGMENTS);
    if (rawBatches.length === 0) return;

    const totalDur = getEffectiveDuration();
    const batchItems = rawBatches.map((b, idx) => {
      const nextStart = idx + 1 < rawBatches.length ? rawBatches[idx + 1].startSec : totalDur;
      const endSec = Math.max(
        b.startSec + 1,
        idx + 1 < rawBatches.length
          ? nextStart
          : Math.max(totalDur, b.startSec + Math.max(1, b.estimatedDurationSec))
      );
      const effectiveKeepStart =
        idx === 0 && typeof overrideKeepStartSec === "number" && Number.isFinite(overrideKeepStartSec)
          ? Math.max(b.keepStartSec, overrideKeepStartSec)
          : b.keepStartSec;
      return {
        raw: { ...b, keepStartSec: effectiveKeepStart },
        coreStartSec: effectiveKeepStart,
        coreEndSec: totalDur > 0 ? Math.min(endSec, totalDur) : endSec,
      };
    });

    const remaining = new Set<number>();
    for (let i = 0; i < batchItems.length; i++) {
      const item = batchItems[i];
      if (item.coreEndSec > item.coreStartSec + 3) {
        const missing = subtractCoveredRanges(
          { start: item.coreStartSec, end: item.coreEndSec },
          scannedRanges,
          3.0
        );
        if (missing.length === 0) continue;
      }
      remaining.add(i);
    }

    let batchesProcessed = 0;
    let batchesSincePredict = 0;
    let failedBatches = 0;
    let wasHoldingForLookahead = false;

    while (remaining.size > 0) {
      if (isStale(gen, signal)) return;
      const playhead = getCurrentPlayhead();
      const nextIdx = pickNextBatchIndex(remaining, batchItems, playhead);
      if (nextIdx === null) break;

      const item = batchItems[nextIdx];
      const dur = getEffectiveDuration();
      const holdDecision = evaluateScanHoldState({
        playheadSec: playhead,
        duration: dur,
        playbackRate: getCurrentPlaybackRate(),
        isVideoPaused: isCurrentMediaPaused(),
        scannedRanges,
        nextBatchStartSec: item.coreStartSec,
        nextBatchEndSec: item.coreEndSec,
        lookaheadMinutes: currentSettings.scanLookaheadMinutes,
        pauseWhenVideoPaused: currentSettings.pauseScanWhenVideoPaused,
        wasHoldingForLookahead,
      });
      if (holdDecision.hold) {
        if (batchesSincePredict > 0) {
          await flushPendingHeadPrediction(gen, signal, dur);
          batchesSincePredict = 0;
          if (isStale(gen, signal)) return;
        }
        wasHoldingForLookahead = holdDecision.reason === "lookahead";
        reportStatus({
          phase: "buffered",
          progress: computeScanProgress(dur),
          message: buildBufferedMessage(holdDecision),
        });
        await waitForScanEvent(1000, signal);
        continue;
      }
      wasHoldingForLookahead = false;

      remaining.delete(nextIdx);
      batchesProcessed += 1;
      batchesSincePredict += 1;

      const b = item.raw;
      reportStatus({
        phase: "scanning_local",
        progress: computeScanProgress(dur),
        message: buildScanningMessage(dur),
      });

      const isFinalPass = !isPartialStream && remaining.size === 0 && failedBatches === 0;
      const nearPlayback =
        playhead >= item.coreStartSec - 15 && playhead <= item.coreEndSec + 90;
      const shouldPredictNow =
        isFinalPass || batchesProcessed <= 2 || batchesSincePredict >= 3 || nearPlayback;
      if (shouldPredictNow) batchesSincePredict = 0;

      try {
        const ok = await encodeAndPredictSlice({
          gen,
          signal,
          audioBase64: uint8ArrayToBase64(new Uint8Array(b.buffer)),
          decodeStartSec: b.decodeStartSec,
          keepStartSec: b.keepStartSec,
          keepEndSec: Number.isFinite(b.keepEndSec) ? b.keepEndSec : null,
          isFinalPass,
          runHeadPredict: shouldPredictNow,
        });
        if (!ok || isStale(gen, signal)) return;
        if (remaining.size > 0) {
          await coolDownBetweenBatches(gen, signal, dur);
        }
      } catch (err) {
        if (err instanceof FatalInferenceError) throw err;
        if (isStale(gen, signal)) return;
        failedBatches += 1;
        if (failedBatches >= MAX_CONSECUTIVE_SLICE_FAILURES) {
          throw err;
        }
      }
    }
  }

  /**
   * Fetch a byte range across a track's observed CDN mirrors, automatically failing over
   * when an edge mirror expires or rejects a request.
   */
  async function fetchRangeWithMirrorFailover(params: {
    signature: string | null;
    primaryUrl: string;
    rangeHeader?: string;
    preferQueryRange?: boolean;
    maxBytes: number;
    allowSimpleGetFallback?: boolean;
    abortIfVideoOnly?: boolean;
    signal: AbortSignal;
  }): Promise<{ resp: FetchedMediaBytes; usedUrl: string }> {
    const candidates: string[] = [];
    if (params.primaryUrl) candidates.push(params.primaryUrl);
    if (params.signature) {
      for (const m of sniffer.getMirrorUrlsForTrack(params.signature)) {
        if (!candidates.includes(m)) candidates.push(m);
      }
    }

    let lastResp: FetchedMediaBytes = {
      ok: false,
      status: 0,
      contentType: "",
      contentRange: "",
      contentLength: 0,
      error: "No mirror URLs available",
    };

    for (const mirrorUrl of candidates.slice(0, 5)) {
      if (params.signal.aborted) {
        throw new DOMException("Aborted", "AbortError");
      }
      const resp = await fetchMediaBytes(mirrorUrl, {
        rangeHeader: params.rangeHeader,
        preferQueryRange: params.preferQueryRange,
        maxBytes: params.maxBytes,
        allowSimpleGetFallback: params.allowSimpleGetFallback,
        abortIfVideoOnly: params.abortIfVideoOnly,
        signal: params.signal,
      });
      if (resp.videoOnly) {
        return { resp, usedUrl: mirrorUrl };
      }
      if (resp.ok && resp.bytes) {
        return { resp, usedUrl: mirrorUrl };
      }
      lastResp = resp;
      if (params.signature) {
        sniffer.markMirrorFailed(params.signature, mirrorUrl);
      }
    }

    return { resp: lastResp, usedUrl: params.primaryUrl };
  }

  /**
   * Execute sidx-guided playback-priority batch scanning with ±1 overlap subsegments
   * and automatic multi-mirror failover.
   */
  async function runSidxGuidedPrefetch(params: {
    signature: string | null;
    activeMirrorUrl: string;
    preferQueryRange?: boolean;
    initSegment: Uint8Array;
    timescale: number;
    sidx: ReturnType<typeof parseSidxBox> & {};
    gen: number;
    signal: AbortSignal;
  }): Promise<boolean> {
    const batches: ByteRangeSlice[] = planSidxPrefetchBatches(
      params.sidx,
      0,
      BATCH_DURATION_SEC,
      MAX_SIDX_BATCHES,
      BATCH_OVERLAP_FRAGMENTS,
      MAX_SIDX_BATCH_BYTES
    );
    if (batches.length === 0) return false;

    const sidxTotalDur = params.sidx.entries.reduce(
      (maxEnd, e) => (e.referenceType === 0 ? Math.max(maxEnd, e.endSec) : maxEnd),
      0
    );
    if (sidxTotalDur > 0 && getEffectiveDuration() <= 0 && currentMedia) {
      currentMedia = { ...currentMedia, duration: sidxTotalDur };
      currentMediaDuration = sidxTotalDur;
    }

    const remaining = new Set<number>();
    for (let i = 0; i < batches.length; i++) {
      const b = batches[i];
      const cStart = b.coreStartSec ?? b.estimatedStartSec ?? 0;
      const cEnd = b.coreEndSec ?? b.estimatedEndSec ?? cStart + BATCH_DURATION_SEC;
      if (cEnd > cStart + 3) {
        const missing = subtractCoveredRanges({ start: cStart, end: cEnd }, scannedRanges, 3.0);
        if (missing.length === 0) continue;
      }
      remaining.add(i);
    }

    let activeUrl = params.activeMirrorUrl;
    let consecutiveSliceFailures = 0;
    let batchesProcessed = 0;
    let batchesSincePredict = 0;
    let retryRound = 0;
    let wasHoldingForLookahead = false;
    const batchAttempts = new Map<number, number>();
    const deferredRetries = new Set<number>();
    const permanentlyFailed = new Set<number>();

    while (remaining.size > 0 || deferredRetries.size > 0) {
      if (isStale(params.gen, params.signal)) return false;

      if (remaining.size === 0 && deferredRetries.size > 0) {
        retryRound += 1;
        const backoffMs = Math.min(3_000, 1_200 * retryRound);
        await sleepAbortable(backoffMs, params.signal);
        if (isStale(params.gen, params.signal)) return false;
        // Refresh active mirror URL in case the player observed a newer signed CDN URL
        if (params.signature) {
          const freshMirrors = sniffer.getMirrorUrlsForTrack(params.signature);
          if (freshMirrors.length > 0) {
            activeUrl = freshMirrors[0];
          }
        }
        consecutiveSliceFailures = 0;
        for (const retryIdx of deferredRetries) {
          const b = batches[retryIdx];
          const cStart = b.coreStartSec ?? b.estimatedStartSec ?? 0;
          const cEnd = b.coreEndSec ?? b.estimatedEndSec ?? cStart + BATCH_DURATION_SEC;
          if (cEnd > cStart + 3) {
            const missing = subtractCoveredRanges({ start: cStart, end: cEnd }, scannedRanges, 3.0);
            if (missing.length === 0) continue;
          }
          remaining.add(retryIdx);
        }
        deferredRetries.clear();
        if (remaining.size === 0) break;
      }

      const playhead = getCurrentPlayhead();
      const batchIdx = pickNextBatchIndex(remaining, batches, playhead);
      if (batchIdx === null) break;

      const sl = batches[batchIdx];
      const dur = Math.max(getEffectiveDuration(), sidxTotalDur);
      const slStart = sl.coreStartSec ?? sl.estimatedStartSec ?? 0;
      const slEnd = sl.coreEndSec ?? sl.estimatedEndSec ?? slStart + BATCH_DURATION_SEC;
      const holdDecision = evaluateScanHoldState({
        playheadSec: playhead,
        duration: dur,
        playbackRate: getCurrentPlaybackRate(),
        isVideoPaused: isCurrentMediaPaused(),
        scannedRanges,
        nextBatchStartSec: slStart,
        nextBatchEndSec: slEnd,
        lookaheadMinutes: currentSettings.scanLookaheadMinutes,
        pauseWhenVideoPaused: currentSettings.pauseScanWhenVideoPaused,
        wasHoldingForLookahead,
      });
      if (holdDecision.hold) {
        if (batchesSincePredict > 0) {
          await flushPendingHeadPrediction(params.gen, params.signal, dur);
          batchesSincePredict = 0;
          if (isStale(params.gen, params.signal)) return false;
        }
        wasHoldingForLookahead = holdDecision.reason === "lookahead";
        reportStatus({
          phase: "buffered",
          progress: computeScanProgress(dur),
          message: buildBufferedMessage(holdDecision),
        });
        await waitForScanEvent(1000, params.signal);
        continue;
      }
      wasHoldingForLookahead = false;

      remaining.delete(batchIdx);
      batchesProcessed += 1;
      batchesSincePredict += 1;

      reportStatus({
        phase: "scanning_local",
        progress: computeScanProgress(dur),
        message: buildScanningMessage(dur),
      });

      const expectedSliceBytes = Math.max(0, sl.byteEnd - sl.byteStart + 1);
      const sliceMaxBytes = Math.min(
        DIRECT_FETCH_MAX_BYTES,
        Math.max(12 * 1024 * 1024, expectedSliceBytes + 1024 * 1024)
      );
      const { resp, usedUrl } = await fetchRangeWithMirrorFailover({
        signature: params.signature,
        primaryUrl: activeUrl,
        rangeHeader: sl.rangeHeader,
        preferQueryRange: params.preferQueryRange,
        maxBytes: sliceMaxBytes,
        signal: params.signal,
      });
      if (isStale(params.gen, params.signal)) return false;

      if (!resp.ok || !resp.bytes) {
        consecutiveSliceFailures += 1;
        const attempts = (batchAttempts.get(batchIdx) ?? 0) + 1;
        batchAttempts.set(batchIdx, attempts);
        if (attempts < MAX_SLICE_RETRY_ATTEMPTS) {
          deferredRetries.add(batchIdx);
        } else {
          permanentlyFailed.add(batchIdx);
        }
        if (consecutiveSliceFailures >= MAX_CONSECUTIVE_SLICE_FAILURES) {
          break;
        }
        continue;
      }

      consecutiveSliceFailures = 0;
      activeUrl = usedUrl;
      const fragBytes = resp.bytes;

      const combined = new Uint8Array(params.initSegment.byteLength + fragBytes.byteLength);
      combined.set(params.initSegment, 0);
      combined.set(fragBytes, params.initSegment.byteLength);

      // Align timestamps directly from actual moof tfdt boxes (with sidx fallback) for 1:1 parity
      const decodeStartSec =
        readFirstMoofTimestampSec(fragBytes, params.timescale, 0) ??
        sl.estimatedStartSec ??
        0;
      const coreOffset = sl.coreByteOffsetInSlice ?? 0;
      const keepStartSec =
        (coreOffset === 0
          ? decodeStartSec
          : readFirstMoofTimestampSec(fragBytes, params.timescale, coreOffset)) ??
        sl.coreStartSec ??
        decodeStartSec;

      const isLastChronological = batchIdx === batches.length - 1;
      let keepEndSec: number | null = null;
      if (!isLastChronological) {
        if (sl.hasRightOverlap && typeof sl.coreByteEndOffsetInSlice === "number") {
          keepEndSec =
            readFirstMoofTimestampSec(fragBytes, params.timescale, sl.coreByteEndOffsetInSlice) ??
            sl.coreEndSec ??
            null;
        } else {
          keepEndSec = sl.coreEndSec ?? null;
        }
      }

      const isFinalPass =
        remaining.size === 0 && deferredRetries.size === 0 && permanentlyFailed.size === 0;
      const coreEnd = keepEndSec ?? sl.coreEndSec ?? keepStartSec + BATCH_DURATION_SEC;
      const nearPlayback = playhead >= keepStartSec - 15 && playhead <= coreEnd + 90;
      const shouldPredictNow =
        isFinalPass || batchesProcessed <= 2 || batchesSincePredict >= 3 || nearPlayback;
      if (shouldPredictNow) batchesSincePredict = 0;

      try {
        const ok = await encodeAndPredictSlice({
          gen: params.gen,
          signal: params.signal,
          audioBase64: uint8ArrayToBase64(combined),
          decodeStartSec,
          keepStartSec,
          keepEndSec,
          isFinalPass,
          runHeadPredict: shouldPredictNow,
        });
        if (!ok || isStale(params.gen, params.signal)) return false;
        if (remaining.size > 0 || deferredRetries.size > 0) {
          await coolDownBetweenBatches(params.gen, params.signal, dur);
        }
      } catch (err) {
        if (err instanceof FatalInferenceError) throw err;
        if (isStale(params.gen, params.signal)) return false;
        consecutiveSliceFailures += 1;
        const attempts = (batchAttempts.get(batchIdx) ?? 0) + 1;
        batchAttempts.set(batchIdx, attempts);
        if (attempts < MAX_SLICE_RETRY_ATTEMPTS) {
          deferredRetries.add(batchIdx);
        } else {
          permanentlyFailed.add(batchIdx);
        }
        if (consecutiveSliceFailures >= MAX_CONSECUTIVE_SLICE_FAILURES) {
          break;
        }
      }
    }

    return scannedRanges.length > 0;
  }

  /**
   * Execute WebM Cues-guided playback-priority batch scanning with ±1 overlap clusters
   * and automatic multi-mirror failover (analogous to ISO BMFF sidx prefetch).
   */
  async function runWebmCuesPrefetch(params: {
    signature: string | null;
    activeMirrorUrl: string;
    preferQueryRange?: boolean;
    initSegment: Uint8Array;
    timestampScaleNs: number;
    cues: ParsedWebmCues;
    gen: number;
    signal: AbortSignal;
  }): Promise<boolean> {
    const batches: ByteRangeSlice[] = planWebmCuesPrefetchBatches(
      params.cues,
      0,
      BATCH_DURATION_SEC,
      MAX_SIDX_BATCHES,
      BATCH_OVERLAP_FRAGMENTS,
      MAX_SIDX_BATCH_BYTES
    );
    if (batches.length === 0) return false;

    const cuesTotalDur = params.cues.entries.reduce((maxEnd, e) => Math.max(maxEnd, e.endSec), 0);
    if (cuesTotalDur > 0 && getEffectiveDuration() <= 0 && currentMedia) {
      currentMedia = { ...currentMedia, duration: cuesTotalDur };
      currentMediaDuration = cuesTotalDur;
    }

    const remaining = new Set<number>();
    for (let i = 0; i < batches.length; i++) {
      const b = batches[i];
      const cStart = b.coreStartSec ?? b.estimatedStartSec ?? 0;
      const cEnd = b.coreEndSec ?? b.estimatedEndSec ?? cStart + BATCH_DURATION_SEC;
      if (cEnd > cStart + 3) {
        const missing = subtractCoveredRanges({ start: cStart, end: cEnd }, scannedRanges, 3.0);
        if (missing.length === 0) continue;
      }
      remaining.add(i);
    }

    let activeUrl = params.activeMirrorUrl;
    let consecutiveSliceFailures = 0;
    let batchesProcessed = 0;
    let batchesSincePredict = 0;
    let retryRound = 0;
    let wasHoldingForLookahead = false;
    const batchAttempts = new Map<number, number>();
    const deferredRetries = new Set<number>();
    const permanentlyFailed = new Set<number>();

    while (remaining.size > 0 || deferredRetries.size > 0) {
      if (isStale(params.gen, params.signal)) return false;

      if (remaining.size === 0 && deferredRetries.size > 0) {
        retryRound += 1;
        const backoffMs = Math.min(3_000, 1_200 * retryRound);
        await sleepAbortable(backoffMs, params.signal);
        if (isStale(params.gen, params.signal)) return false;
        if (params.signature) {
          const freshMirrors = sniffer.getMirrorUrlsForTrack(params.signature);
          if (freshMirrors.length > 0) {
            activeUrl = freshMirrors[0];
          }
        }
        consecutiveSliceFailures = 0;
        for (const retryIdx of deferredRetries) {
          const b = batches[retryIdx];
          const cStart = b.coreStartSec ?? b.estimatedStartSec ?? 0;
          const cEnd = b.coreEndSec ?? b.estimatedEndSec ?? cStart + BATCH_DURATION_SEC;
          if (cEnd > cStart + 3) {
            const missing = subtractCoveredRanges({ start: cStart, end: cEnd }, scannedRanges, 3.0);
            if (missing.length === 0) continue;
          }
          remaining.add(retryIdx);
        }
        deferredRetries.clear();
        if (remaining.size === 0) break;
      }

      const playhead = getCurrentPlayhead();
      const batchIdx = pickNextBatchIndex(remaining, batches, playhead);
      if (batchIdx === null) break;

      const sl = batches[batchIdx];
      const dur = Math.max(getEffectiveDuration(), cuesTotalDur);
      const slStart = sl.coreStartSec ?? sl.estimatedStartSec ?? 0;
      const slEnd = sl.coreEndSec ?? sl.estimatedEndSec ?? slStart + BATCH_DURATION_SEC;
      const holdDecision = evaluateScanHoldState({
        playheadSec: playhead,
        duration: dur,
        playbackRate: getCurrentPlaybackRate(),
        isVideoPaused: isCurrentMediaPaused(),
        scannedRanges,
        nextBatchStartSec: slStart,
        nextBatchEndSec: slEnd,
        lookaheadMinutes: currentSettings.scanLookaheadMinutes,
        pauseWhenVideoPaused: currentSettings.pauseScanWhenVideoPaused,
        wasHoldingForLookahead,
      });
      if (holdDecision.hold) {
        if (batchesSincePredict > 0) {
          await flushPendingHeadPrediction(params.gen, params.signal, dur);
          batchesSincePredict = 0;
          if (isStale(params.gen, params.signal)) return false;
        }
        wasHoldingForLookahead = holdDecision.reason === "lookahead";
        reportStatus({
          phase: "buffered",
          progress: computeScanProgress(dur),
          message: buildBufferedMessage(holdDecision),
        });
        await waitForScanEvent(1000, params.signal);
        continue;
      }
      wasHoldingForLookahead = false;

      remaining.delete(batchIdx);
      batchesProcessed += 1;
      batchesSincePredict += 1;

      reportStatus({
        phase: "scanning_local",
        progress: computeScanProgress(dur),
        message: buildScanningMessage(dur),
      });

      const expectedSliceBytes = Math.max(0, sl.byteEnd - sl.byteStart + 1);
      const sliceMaxBytes = Math.min(
        DIRECT_FETCH_MAX_BYTES,
        Math.max(12 * 1024 * 1024, expectedSliceBytes + 1024 * 1024)
      );
      const { resp, usedUrl } = await fetchRangeWithMirrorFailover({
        signature: params.signature,
        primaryUrl: activeUrl,
        rangeHeader: sl.rangeHeader,
        preferQueryRange: params.preferQueryRange,
        maxBytes: sliceMaxBytes,
        signal: params.signal,
      });
      if (isStale(params.gen, params.signal)) return false;

      if (!resp.ok || !resp.bytes) {
        consecutiveSliceFailures += 1;
        const attempts = (batchAttempts.get(batchIdx) ?? 0) + 1;
        batchAttempts.set(batchIdx, attempts);
        if (attempts < MAX_SLICE_RETRY_ATTEMPTS) {
          deferredRetries.add(batchIdx);
        } else {
          permanentlyFailed.add(batchIdx);
        }
        if (consecutiveSliceFailures >= MAX_CONSECUTIVE_SLICE_FAILURES) {
          break;
        }
        continue;
      }

      consecutiveSliceFailures = 0;
      activeUrl = usedUrl;

      const { clusters } = extractWebmClusters(resp.bytes, params.timestampScaleNs, true);
      if (clusters.length === 0) {
        consecutiveSliceFailures += 1;
        if (consecutiveSliceFailures >= MAX_CONSECUTIVE_SLICE_FAILURES) break;
        continue;
      }

      const assembled = assembleWebmClusters(params.initSegment, clusters, params.timestampScaleNs);
      if (!assembled) continue;

      const decodeStartSec = assembled.decodeStartSec;
      const keepStartSec = sl.coreStartSec ?? decodeStartSec;
      const isLastChronological = batchIdx === batches.length - 1;
      const keepEndSec = isLastChronological ? null : (sl.coreEndSec ?? null);

      const isFinalPass =
        remaining.size === 0 && deferredRetries.size === 0 && permanentlyFailed.size === 0;
      const coreEnd = keepEndSec ?? sl.coreEndSec ?? keepStartSec + BATCH_DURATION_SEC;
      const nearPlayback = playhead >= keepStartSec - 15 && playhead <= coreEnd + 90;
      const shouldPredictNow =
        isFinalPass || batchesProcessed <= 2 || batchesSincePredict >= 3 || nearPlayback;
      if (shouldPredictNow) batchesSincePredict = 0;

      try {
        const ok = await encodeAndPredictSlice({
          gen: params.gen,
          signal: params.signal,
          audioBase64: uint8ArrayToBase64(new Uint8Array(assembled.buffer)),
          decodeStartSec,
          keepStartSec,
          keepEndSec,
          isFinalPass,
          runHeadPredict: shouldPredictNow,
        });
        if (!ok || isStale(params.gen, params.signal)) return false;
        if (remaining.size > 0 || deferredRetries.size > 0) {
          await coolDownBetweenBatches(params.gen, params.signal, dur);
        }
      } catch (err) {
        if (err instanceof FatalInferenceError) throw err;
        if (isStale(params.gen, params.signal)) return false;
        consecutiveSliceFailures += 1;
        const attempts = (batchAttempts.get(batchIdx) ?? 0) + 1;
        batchAttempts.set(batchIdx, attempts);
        if (attempts < MAX_SLICE_RETRY_ATTEMPTS) {
          deferredRetries.add(batchIdx);
        } else {
          permanentlyFailed.add(batchIdx);
        }
        if (consecutiveSliceFailures >= MAX_CONSECUTIVE_SLICE_FAILURES) {
          break;
        }
      }
    }

    return scannedRanges.length > 0;
  }

  /**
   * Tier 1: Speculative prefetching on verified audio network streams or direct media src.
   * Supports both ISO BMFF (fMP4 `sidx`) and WebM/EBML (`Cues`), query-range (`?range=`)
   * zero-preflight delivery, container video-only filtering, and CDN mirror failover.
   */
  async function trySpeculativePrefetch(
    mediaEl: HTMLMediaElement,
    gen: number,
    signal: AbortSignal
  ): Promise<boolean> {
    if (
      isStale(gen, signal) ||
      !currentSettings.speculativePrefetch ||
      isPrefetchRunning ||
      fatalErrorEncountered
    ) {
      return false;
    }

    const candidates: Array<{
      signature: string | null;
      url: string;
      mirrorUrls: string[];
      totalBytes: number;
      usesQueryRange: boolean;
      score: number;
      verdict: RankedAudioCandidate["verdict"];
      mseSizeMatches: number;
      isDirect: boolean;
    }> = [];

    const ranked: RankedAudioCandidate[] = sniffer.getRankedAudioCandidates();
    for (const cand of ranked) {
      candidates.push({
        signature: cand.signature,
        url: cand.url,
        mirrorUrls: cand.mirrorUrls,
        totalBytes: cand.totalBytes,
        usesQueryRange: cand.usesQueryRange,
        score: cand.score,
        verdict: cand.verdict,
        mseSizeMatches: cand.mseSizeMatches,
        isDirect: false,
      });
    }

    const directSrc = mediaEl.currentSrc || mediaEl.src || "";
    if (directSrc.startsWith("http://") || directSrc.startsWith("https://")) {
      if (!candidates.some((c) => c.mirrorUrls.includes(directSrc))) {
        candidates.push({
          signature: null,
          url: directSrc,
          mirrorUrls: [directSrc],
          totalBytes: 0,
          usesQueryRange: usesQueryRangeProtocol(directSrc),
          score: 200,
          verdict: "unknown",
          mseSizeMatches: 0,
          isDirect: true,
        });
      }
    }

    if (candidates.length === 0 || !backoff.canProbe()) {
      return false;
    }

    isPrefetchRunning = true;
    lastTier1AttemptAt = Date.now();
    const getSettledMediaDuration = (): number =>
      mediaEl.readyState >= 1 && Number.isFinite(mediaEl.duration) && mediaEl.duration > 15
        ? mediaEl.duration
        : 0;
    let deferredMuxedCandidate: {
      signature: string | null;
      activeMirrorUrl: string;
      preferQueryRange: boolean;
      totalBytes: number;
      probeBytes: Uint8Array;
      isFullFile: boolean;
      contentRange: string;
    } | null = null;

    try {
      for (const cand of candidates) {
        if (isStale(gen, signal)) return false;
        const targetUrl = cand.url;

        currentMode = cand.isDirect ? "direct" : "prefetch";
        reportStatus({
          phase: "fetching_audio",
          progress: computeScanProgress(getEffectiveDuration()),
          message: "Probing audio stream for local scan...",
        });

        // Strategy B: Sequential segment URL template guessing (e.g. seg-12.m4s, ?sq=12)
        const seqPattern = detectSequentialUrlPattern(targetUrl);
        if (seqPattern && backoff.canProbe()) {
          const mseTrack = sniffer.getPrimaryMseTrack();
          const guessedUrls = [targetUrl, ...guessNextSegmentUrls(targetUrl, 8)];
          const guessedBuffers: Uint8Array[] = [];

          for (const guessUrl of guessedUrls) {
            if (isStale(gen, signal) || !backoff.canProbe()) break;
            const resp = await fetchMediaBytes(guessUrl, {
              maxBytes: 4 * 1024 * 1024,
              signal,
            });
            if (isStale(gen, signal)) return false;
            if (!resp.ok || !resp.bytes) {
              backoff.recordFailure(resp.status);
              continue;
            }
            backoff.recordSuccess();
            guessedBuffers.push(resp.bytes);
          }

          if (guessedBuffers.length > 0) {
            const initSeg = mseTrack?.initSegment;
            const totalBytes =
              (initSeg?.byteLength ?? 0) +
              guessedBuffers.reduce((acc, b) => acc + b.byteLength, 0);
            const merged = new Uint8Array(totalBytes);
            let pos = 0;
            if (initSeg) {
              merged.set(initSeg, 0);
              pos += initSeg.byteLength;
            }
            for (const buf of guessedBuffers) {
              merged.set(buf, pos);
              pos += buf.byteLength;
            }
            try {
              await processFmp4Buffer(merged.buffer, gen, signal, undefined, true);
              if (scannedRanges.length > 0) return true;
            } catch (err) {
              if (err instanceof FatalInferenceError) throw err;
              // Fall through to Strategy A if container needs full header probing
            }
          }
        }

        // Fast Path: For small high-confidence audio streams, perform a single CORS-safelisted
        // clean GET (no Range header -> zero OPTIONS preflight). For larger query-range DASH
        // streams (> 6 MB), prefer 64 KB header probing + Cues/sidx playback-priority batching
        // so the first 60s around the playhead decodes immediately without waiting for full download.
        const fullGetCap = cand.usesQueryRange ? 6 * 1024 * 1024 : SIMPLE_FULL_GET_MAX_BYTES;
        const preferSingleFullGet =
          !seqPattern &&
          cand.totalBytes > 0 &&
          cand.totalBytes <= fullGetCap &&
          (cand.verdict === "audio" || cand.mseSizeMatches > 0 || cand.score >= 400);

        if (preferSingleFullGet) {
          const fullGet = await fetchRangeWithMirrorFailover({
            signature: cand.signature,
            primaryUrl: targetUrl,
            rangeHeader: undefined,
            preferQueryRange: cand.usesQueryRange,
            maxBytes: DIRECT_FETCH_MAX_BYTES,
            abortIfVideoOnly: true,
            signal,
          });
          if (isStale(gen, signal)) return false;

          if (fullGet.resp.videoOnly) {
            if (cand.signature) {
              sniffer.markTrackVerdict(cand.signature, "video_only");
              activeMediaUsedTracks.add(cand.signature);
            }
            continue;
          }

          if (fullGet.resp.ok && fullGet.resp.bytes) {
            const fullBuf = fullGet.resp.bytes.buffer.slice(
              fullGet.resp.bytes.byteOffset,
              fullGet.resp.bytes.byteOffset + fullGet.resp.bytes.byteLength
            ) as ArrayBuffer;
            if (isContainerVideoOnly(fullBuf)) {
              if (cand.signature) {
                sniffer.markTrackVerdict(cand.signature, "video_only");
                activeMediaUsedTracks.add(cand.signature);
              }
              continue;
            }
            const settledDur = getSettledMediaDuration();
            if (looksLikeWebmHeader(fullGet.resp.bytes)) {
              const wInfo = inspectWebmTracks(fullBuf);
              if (
                wInfo.durationSec > 0 &&
                isContainerDurationMismatch(wInfo.durationSec, settledDur, true)
              ) {
                continue;
              }
              if (cand.signature && wInfo.hasTracks && wInfo.hasAudio) {
                sniffer.markTrackVerdict(cand.signature, wInfo.hasVideo ? "muxed" : "audio");
                activeMediaUsedTracks.add(cand.signature);
              }
            } else {
              const fullInfo = inspectIsoBmffTracks(fullBuf);
              const fullSidx = parseSidxBox(fullBuf, 0);
              const fullSidxDur = fullSidx
                ? fullSidx.entries.reduce(
                    (maxEnd, e) => (e.referenceType === 0 ? Math.max(maxEnd, e.endSec) : maxEnd),
                    0
                  )
                : 0;
              if (fullSidxDur > 0 && isContainerDurationMismatch(fullSidxDur, settledDur, true)) {
                continue;
              }
              if (cand.signature && fullInfo.hasMoov && fullInfo.hasAudio) {
                sniffer.markTrackVerdict(cand.signature, fullInfo.hasVideo ? "muxed" : "audio");
                activeMediaUsedTracks.add(cand.signature);
              }
            }
            try {
              if (cand.signature) activeMediaUsedTracks.add(cand.signature);
              await processFmp4Buffer(fullBuf, gen, signal);
              if (isFullMediaCovered(scannedRanges, getEffectiveDuration())) return true;
            } catch (err) {
              if (err instanceof FatalInferenceError) throw err;
            }
            // If full GET was incomplete or left unscanned ranges, fall through to Strategy A
            // (sidx / WebM Cues / byte-range) to recover the remaining segments.
          }
        }

        // Strategy A: Probe initial bytes (64KB) with mirror failover to inspect ISO BMFF or WebM.
        // Uses `?range=` query delivery when supported (zero CORS preflight).
        const { resp: probeResp, usedUrl } = await fetchRangeWithMirrorFailover({
          signature: cand.signature,
          primaryUrl: targetUrl,
          rangeHeader: `bytes=0-${SIDX_PROBE_BYTES - 1}`,
          preferQueryRange: cand.usesQueryRange,
          maxBytes: DIRECT_FETCH_MAX_BYTES,
          allowSimpleGetFallback: !cand.usesQueryRange,
          abortIfVideoOnly: true,
          signal,
        });
        if (isStale(gen, signal)) return false;

        if (probeResp.videoOnly) {
          if (cand.signature) {
            sniffer.markTrackVerdict(cand.signature, "video_only");
            activeMediaUsedTracks.add(cand.signature);
          }
          continue;
        }

        if (!probeResp.ok || !probeResp.bytes) {
          continue;
        }

        let probeBytes = probeResp.bytes;
        let probeBuffer = probeBytes.buffer.slice(
          probeBytes.byteOffset,
          probeBytes.byteOffset + probeBytes.byteLength
        ) as ArrayBuffer;

        // Query-range servers return HTTP 200 even for a 64 KB partial slice — distinguish true
        // full-file responses from 64 KB query-range probe slices!
        const isFullFileProbe =
          probeResp.status === 200 &&
          (!probeResp.usedQueryRange ||
            probeBytes.byteLength < SIDX_PROBE_BYTES ||
            (cand.totalBytes > 0 && probeBytes.byteLength >= cand.totalBytes));

        // --- Branch A-WebM: EBML / Matroska / WebM container (e.g. Opus audio streams) ---
        if (looksLikeWebmHeader(probeBytes)) {
          const webmInfo = inspectWebmTracks(probeBuffer);
          if (webmInfo.hasTracks && !webmInfo.hasAudio && webmInfo.hasVideo) {
            if (cand.signature) {
              sniffer.markTrackVerdict(cand.signature, "video_only");
              activeMediaUsedTracks.add(cand.signature);
            }
            continue;
          }
          if (
            webmInfo.durationSec > 0 &&
            isContainerDurationMismatch(webmInfo.durationSec, getSettledMediaDuration(), true)
          ) {
            continue;
          }
          if (webmInfo.hasTracks && webmInfo.hasAudio) {
            if (cand.signature) {
              sniffer.markTrackVerdict(cand.signature, webmInfo.hasVideo ? "muxed" : "audio");
              activeMediaUsedTracks.add(cand.signature);
            }
            if (
              webmInfo.hasVideo &&
              !deferredMuxedCandidate &&
              cand !== candidates[candidates.length - 1]
            ) {
              deferredMuxedCandidate = {
                signature: cand.signature,
                activeMirrorUrl: usedUrl,
                preferQueryRange: cand.usesQueryRange,
                totalBytes: cand.totalBytes,
                probeBytes,
                isFullFile: isFullFileProbe,
                contentRange: probeResp.contentRange,
              };
              continue;
            }
          }

          if (isFullFileProbe) {
            try {
              await processFmp4Buffer(probeBuffer, gen, signal);
              if (scannedRanges.length > 0) return true;
            } catch (err) {
              if (err instanceof FatalInferenceError) throw err;
            }
            continue;
          }

          const parsedRangeW = probeResp.contentRange
            ? parseContentRangeHeader(probeResp.contentRange)
            : null;
          const knownTotalW = parsedRangeW?.total ?? (cand.totalBytes > 0 ? cand.totalBytes : 0);

          // Resolve WebM Cues (either already inside initial 64 KB probe or via 1 targeted range fetch)
          let webmCues: ParsedWebmCues | null = null;
          if (webmInfo.cuesInBuffer) {
            webmCues = parseWebmCues({
              buffer: probeBuffer,
              cuesOffsetInBuffer: webmInfo.cuesInBuffer.offset,
              segmentDataOffset: webmInfo.segmentDataOffset,
              timestampScaleNs: webmInfo.timestampScaleNs,
              totalFileBytes: knownTotalW || undefined,
              cuesFileOffset: webmInfo.cuesFileOffset,
              durationSec: webmInfo.durationSec || getEffectiveDuration(),
            });
          } else if (
            webmInfo.cuesDeclaredEnd &&
            webmInfo.cuesDeclaredEnd > probeBytes.byteLength &&
            webmInfo.cuesDeclaredEnd <= MAX_SIDX_HEADER_BYTES &&
            webmInfo.cuesFileOffset !== null
          ) {
            const cuesResp = await fetchRangeWithMirrorFailover({
              signature: cand.signature,
              primaryUrl: usedUrl,
              rangeHeader: `bytes=${webmInfo.cuesFileOffset}-${webmInfo.cuesDeclaredEnd - 1}`,
              preferQueryRange: cand.usesQueryRange,
              maxBytes: MAX_SIDX_HEADER_BYTES,
              signal,
            });
            if (isStale(gen, signal)) return false;
            if (cuesResp.resp.ok && cuesResp.resp.bytes) {
              const cBuf = cuesResp.resp.bytes.buffer.slice(
                cuesResp.resp.bytes.byteOffset,
                cuesResp.resp.bytes.byteOffset + cuesResp.resp.bytes.byteLength
              ) as ArrayBuffer;
              webmCues = parseWebmCues({
                buffer: cBuf,
                cuesOffsetInBuffer: 0,
                segmentDataOffset: webmInfo.segmentDataOffset,
                timestampScaleNs: webmInfo.timestampScaleNs,
                totalFileBytes: knownTotalW || undefined,
                cuesFileOffset: webmInfo.cuesFileOffset,
                durationSec: webmInfo.durationSec || getEffectiveDuration(),
              });
            }
          } else if (webmInfo.cuesFileOffset !== null && webmInfo.cuesFileOffset >= 0) {
            const fetchStart = webmInfo.cuesFileOffset;
            const fetchEnd =
              knownTotalW > fetchStart
                ? Math.min(knownTotalW - 1, fetchStart + 256 * 1024 - 1)
                : fetchStart + 128 * 1024 - 1;
            const cuesResp = await fetchRangeWithMirrorFailover({
              signature: cand.signature,
              primaryUrl: usedUrl,
              rangeHeader: `bytes=${fetchStart}-${fetchEnd}`,
              preferQueryRange: cand.usesQueryRange,
              maxBytes: MAX_SIDX_HEADER_BYTES,
              signal,
            });
            if (isStale(gen, signal)) return false;
            if (cuesResp.resp.ok && cuesResp.resp.bytes) {
              const cBuf = cuesResp.resp.bytes.buffer.slice(
                cuesResp.resp.bytes.byteOffset,
                cuesResp.resp.bytes.byteOffset + cuesResp.resp.bytes.byteLength
              ) as ArrayBuffer;
              webmCues = parseWebmCues({
                buffer: cBuf,
                cuesOffsetInBuffer: 0,
                segmentDataOffset: webmInfo.segmentDataOffset,
                timestampScaleNs: webmInfo.timestampScaleNs,
                totalFileBytes: knownTotalW || undefined,
                cuesFileOffset: webmInfo.cuesFileOffset,
                durationSec: webmInfo.durationSec || getEffectiveDuration(),
              });
            }
          }

          if (webmCues && webmCues.entries.length > 0 && webmInfo.initSegment) {
            const cuesDur = webmCues.entries.reduce((maxEnd, e) => Math.max(maxEnd, e.endSec), 0);
            if (isContainerDurationMismatch(cuesDur, getSettledMediaDuration(), true)) {
              continue;
            }
            try {
              if (cand.signature) activeMediaUsedTracks.add(cand.signature);
              const ok = await runWebmCuesPrefetch({
                signature: cand.signature,
                activeMirrorUrl: usedUrl,
                preferQueryRange: cand.usesQueryRange,
                initSegment: webmInfo.initSegment,
                timestampScaleNs: webmInfo.timestampScaleNs,
                cues: webmCues,
                gen,
                signal,
              });
              if (ok) return true;
            } catch (err) {
              if (err instanceof FatalInferenceError) throw err;
            }
            continue;
          }

          // WebM without parseable Cues: if total size is modest, extrapolate byte ranges
          if (knownTotalW > probeBytes.byteLength && knownTotalW <= DIRECT_FETCH_MAX_BYTES) {
            const extraSlices = planByteRangeExtrapolation({
              lastObservedByteEnd: probeBytes.byteLength - 1,
              totalBytes: knownTotalW,
              chunkBytes: 4 * 1024 * 1024,
              maxSlices: 6,
            });
            const parts: Uint8Array[] = [probeBytes];
            let activeUrl = usedUrl;
            for (const sl of extraSlices) {
              if (isStale(gen, signal)) return false;
              const r = await fetchRangeWithMirrorFailover({
                signature: cand.signature,
                primaryUrl: activeUrl,
                rangeHeader: sl.rangeHeader,
                preferQueryRange: cand.usesQueryRange,
                maxBytes: 8 * 1024 * 1024,
                signal,
              });
              if (!r.resp.ok || !r.resp.bytes) break;
              activeUrl = r.usedUrl;
              parts.push(r.resp.bytes);
            }
            const total = parts.reduce((acc, p) => acc + p.byteLength, 0);
            const merged = new Uint8Array(total);
            let off = 0;
            for (const p of parts) {
              merged.set(p, off);
              off += p.byteLength;
            }
            try {
              await processFmp4Buffer(merged.buffer, gen, signal);
              if (scannedRanges.length > 0) return true;
            } catch (err) {
              if (err instanceof FatalInferenceError) throw err;
            }
          }
          continue;
        }

        // --- Branch A-ISO BMFF: fMP4 / MP4 / M4A container ---
        let info = inspectIsoBmffTracks(probeBuffer);

        // Immediately skip pure video-only ISO BMFF tracks (hdlr === "vide", no "soun")!
        if (info.hasMoov && !info.hasAudio && info.hasVideo) {
          if (cand.signature) {
            sniffer.markTrackVerdict(cand.signature, "video_only");
            activeMediaUsedTracks.add(cand.signature);
          }
          continue;
        }

        if (info.hasMoov && info.hasAudio) {
          if (cand.signature) {
            sniffer.markTrackVerdict(cand.signature, info.hasVideo ? "muxed" : "audio");
            activeMediaUsedTracks.add(cand.signature);
          }
          // If this is a muxed audio+video container and there are still unchecked candidates,
          // defer it so a smaller dedicated audio-only track wins first!
          if (info.hasVideo && !deferredMuxedCandidate && cand !== candidates[candidates.length - 1]) {
            deferredMuxedCandidate = {
              signature: cand.signature,
              activeMirrorUrl: usedUrl,
              preferQueryRange: cand.usesQueryRange,
              totalBytes: cand.totalBytes,
              probeBytes,
              isFullFile: isFullFileProbe,
              contentRange: probeResp.contentRange,
            };
            continue;
          }
        }

        // If sidx box header is present but extends beyond initial 64KB probe, fetch complete sidx!
        if (
          !info.hasSidx &&
          info.sidxDeclaredEnd &&
          info.sidxDeclaredEnd > probeBytes.byteLength &&
          info.sidxDeclaredEnd <= MAX_SIDX_HEADER_BYTES
        ) {
          const fullHeader = await fetchRangeWithMirrorFailover({
            signature: cand.signature,
            primaryUrl: usedUrl,
            rangeHeader: `bytes=0-${info.sidxDeclaredEnd - 1}`,
            preferQueryRange: cand.usesQueryRange,
            maxBytes: MAX_SIDX_HEADER_BYTES,
            signal,
          });
          if (isStale(gen, signal)) return false;
          if (fullHeader.resp.ok && fullHeader.resp.bytes) {
            probeBytes = fullHeader.resp.bytes;
            probeBuffer = probeBytes.buffer.slice(
              probeBytes.byteOffset,
              probeBytes.byteOffset + probeBytes.byteLength
            ) as ArrayBuffer;
            info = inspectIsoBmffTracks(probeBuffer);
          }
        }

        // Case A1: Server returned full file
        if (isFullFileProbe) {
          try {
            await processFmp4Buffer(probeBuffer, gen, signal);
            if (scannedRanges.length > 0) return true;
          } catch (err) {
            if (err instanceof FatalInferenceError) throw err;
          }
          continue;
        }

        // Case A2: ISO BMFF `sidx` box found -> playback-priority batch prefetch with ±1 overlap!
        // Works for ANY duration / file size without needing the entire file in memory.
        const sidx = parseSidxBox(probeBuffer, 0);
        if (sidx && sidx.entries.length > 0 && info.initSegment) {
          const parsedRangeSidx = probeResp.contentRange
            ? parseContentRangeHeader(probeResp.contentRange)
            : null;
          const knownTotalSidx = parsedRangeSidx?.total ?? (cand.totalBytes > 0 ? cand.totalBytes : 0);
          const sidxTotalDur = sidx.entries.reduce(
            (maxEnd, e) => (e.referenceType === 0 ? Math.max(maxEnd, e.endSec) : maxEnd),
            0
          );
          const sidxLastByte = sidx.entries.reduce(
            (maxEnd, e) => (e.referenceType === 0 ? Math.max(maxEnd, e.byteEnd) : maxEnd),
            0
          );
          const sidxReachesFileEnd =
            knownTotalSidx <= 0 || sidxLastByte >= knownTotalSidx * 0.9;
          if (isContainerDurationMismatch(sidxTotalDur, getSettledMediaDuration(), sidxReachesFileEnd)) {
            continue;
          }
          try {
            if (cand.signature) activeMediaUsedTracks.add(cand.signature);
            const ok = await runSidxGuidedPrefetch({
              signature: cand.signature,
              activeMirrorUrl: usedUrl,
              preferQueryRange: cand.usesQueryRange,
              initSegment: info.initSegment,
              timescale: info.timescale,
              sidx,
              gen,
              signal,
            });
            if (ok) return true;
          } catch (err) {
            if (err instanceof FatalInferenceError) throw err;
          }
          continue;
        }

        // Case A3: Non-sidx rangeable audio stream of modest total size -> extrapolate byte ranges
        const parsedRange = probeResp.contentRange
          ? parseContentRangeHeader(probeResp.contentRange)
          : null;
        const knownTotal = parsedRange?.total ?? (cand.totalBytes > 0 ? cand.totalBytes : null);
        const lastObservedEnd = parsedRange?.end ?? probeBytes.byteLength - 1;
        if (knownTotal && knownTotal <= DIRECT_FETCH_MAX_BYTES) {
          const extraSlices = planByteRangeExtrapolation({
            lastObservedByteEnd: lastObservedEnd,
            totalBytes: knownTotal,
            chunkBytes: 4 * 1024 * 1024,
            maxSlices: 6,
          });
          const parts: Uint8Array[] = [probeBytes];
          let activeUrl = usedUrl;
          for (const sl of extraSlices) {
            if (isStale(gen, signal)) return false;
            const r = await fetchRangeWithMirrorFailover({
              signature: cand.signature,
              primaryUrl: activeUrl,
              rangeHeader: sl.rangeHeader,
              preferQueryRange: cand.usesQueryRange,
              maxBytes: 8 * 1024 * 1024,
              signal,
            });
            if (!r.resp.ok || !r.resp.bytes) break;
            activeUrl = r.usedUrl;
            parts.push(r.resp.bytes);
          }
          const total = parts.reduce((acc, p) => acc + p.byteLength, 0);
          const merged = new Uint8Array(total);
          let off = 0;
          for (const p of parts) {
            merged.set(p, off);
            off += p.byteLength;
          }
          try {
            await processFmp4Buffer(merged.buffer, gen, signal);
            if (scannedRanges.length > 0) return true;
          } catch (err) {
            if (err instanceof FatalInferenceError) throw err;
          }
        }
      }

      // If no pure-audio stream succeeded, try deferred muxed audio+video candidate (if modest size)
      if (deferredMuxedCandidate && !isStale(gen, signal)) {
        const mux = deferredMuxedCandidate;
        const parsedRange = mux.contentRange ? parseContentRangeHeader(mux.contentRange) : null;
        const knownTotal = parsedRange?.total ?? (mux.totalBytes > 0 ? mux.totalBytes : null);
        if (mux.isFullFile) {
          const buf = mux.probeBytes.buffer.slice(
            mux.probeBytes.byteOffset,
            mux.probeBytes.byteOffset + mux.probeBytes.byteLength
          ) as ArrayBuffer;
          await processFmp4Buffer(buf, gen, signal);
          if (scannedRanges.length > 0) return true;
        } else if (knownTotal && knownTotal <= DIRECT_FETCH_MAX_BYTES) {
          const extraSlices = planByteRangeExtrapolation({
            lastObservedByteEnd: parsedRange?.end ?? mux.probeBytes.byteLength - 1,
            totalBytes: knownTotal,
            chunkBytes: 4 * 1024 * 1024,
            maxSlices: 6,
          });
          const parts: Uint8Array[] = [mux.probeBytes];
          let activeUrl = mux.activeMirrorUrl;
          for (const sl of extraSlices) {
            if (isStale(gen, signal)) return false;
            const r = await fetchRangeWithMirrorFailover({
              signature: mux.signature,
              primaryUrl: activeUrl,
              rangeHeader: sl.rangeHeader,
              preferQueryRange: mux.preferQueryRange,
              maxBytes: 8 * 1024 * 1024,
              signal,
            });
            if (!r.resp.ok || !r.resp.bytes) break;
            activeUrl = r.usedUrl;
            parts.push(r.resp.bytes);
          }
          const total = parts.reduce((acc, p) => acc + p.byteLength, 0);
          const merged = new Uint8Array(total);
          let off = 0;
          for (const p of parts) {
            merged.set(p, off);
            off += p.byteLength;
          }
          await processFmp4Buffer(merged.buffer, gen, signal);
          if (scannedRanges.length > 0) return true;
        }
      }

      return scannedRanges.length > 0;
    } finally {
      if (gen === generation) {
        isPrefetchRunning = false;
      }
    }
  }

  /**
   * Tier 2: Process audio fragments (fMP4 or WebM/Opus) passively captured from MSE
   * `SourceBuffer.appendBuffer`. Splits non-contiguous seek islands into separate decode
   * windows and prepends 1 left-overlap fragment for seamless codec/encoder boundary context.
   */
  async function flushMseCapturedFragments(gen: number, signal: AbortSignal): Promise<boolean> {
    if (isStale(gen, signal)) {
      return false;
    }
    if (isPrefetchRunning || isMseFlushRunning || fatalErrorEncountered) {
      mseFlushPending = true;
      return false;
    }
    const track = sniffer.getPrimaryMseTrack();
    if (!track || !track.initSegment || track.fragments.length === 0) return false;
    activeMediaMseIds.add(track.sourceBufferId);
    if (activeMseTrackId !== track.sourceBufferId) {
      activeMseTrackId = track.sourceBufferId;
      mseEncodedFragStarts.clear();
    }

    // Snapshot fragments before awaiting async IPC so concurrent appends/evictions never shift indices
    const allFrags = [...track.fragments];
    const freshIndices: number[] = [];
    let markedAlreadyCovered = false;
    for (let i = 0; i < allFrags.length; i++) {
      const bucket = Math.round(allFrags[i].startSec * 10);
      if (mseEncodedFragStarts.has(bucket)) continue;

      if (scannedRanges.length > 0) {
        const fragStart = allFrags[i].startSec;
        const fragEnd =
          i + 1 < allFrags.length && allFrags[i + 1].startSec - fragStart <= 15.0
            ? allFrags[i + 1].startSec
            : fragStart + 4.0;
        const missing = subtractCoveredRanges({ start: fragStart, end: fragEnd }, scannedRanges, 2.0);
        if (missing.length === 0) {
          mseEncodedFragStarts.add(bucket);
          markedAlreadyCovered = true;
          continue;
        }
      }

      freshIndices.push(i);
    }
    if (markedAlreadyCovered) {
      sniffer.pruneEncodedMseFragments(track.sourceBufferId, mseEncodedFragStarts);
    }
    if (freshIndices.length === 0) return false;

    // Group fresh fragments into contiguous time runs (gap <= 15s) so seeks never concatenate
    // disjoint timestamps into a single decoder buffer.
    const runs: Array<{ indices: number[]; padLeftIdx: number | null }> = [];
    let curRun: number[] = [freshIndices[0]];
    for (let k = 1; k < freshIndices.length; k++) {
      const prevIdx = freshIndices[k - 1];
      const nextIdx = freshIndices[k];
      const gap = allFrags[nextIdx].startSec - allFrags[prevIdx].startSec;
      if (gap <= 15.0 && nextIdx === prevIdx + 1) {
        curRun.push(nextIdx);
      } else {
        const firstIdx = curRun[0];
        const padLeftIdx =
          firstIdx > 0 && allFrags[firstIdx].startSec - allFrags[firstIdx - 1].startSec <= 15.0
            ? firstIdx - 1
            : null;
        runs.push({ indices: curRun, padLeftIdx });
        curRun = [nextIdx];
      }
    }
    {
      const firstIdx = curRun[0];
      const padLeftIdx =
        firstIdx > 0 && allFrags[firstIdx].startSec - allFrags[firstIdx - 1].startSec <= 15.0
          ? firstIdx - 1
          : null;
      runs.push({ indices: curRun, padLeftIdx });
    }

    isMseFlushRunning = true;
    mseFlushPending = false;
    currentMode = "mse";
    let processedAny = false;
    try {
      for (const run of runs) {
        if (isStale(gen, signal)) return false;

        const selectedFrags: CapturedMseFragment[] = [];
        if (run.padLeftIdx !== null) {
          selectedFrags.push(allFrags[run.padLeftIdx]);
        }
        for (const idx of run.indices) {
          selectedFrags.push(allFrags[idx]);
        }

        const coreStartSec = allFrags[run.indices[0]].startSec;
        const assembled = assembleMseAudioWindow(track, selectedFrags);
        if (!assembled) continue;

        if (assembled.format === "webm") {
          // For WebM, `assembleMseAudioWindow` already rebased Cluster timestamps to 0 and
          // returned the true `decodeStartSec`. Encode directly (or in 60s chunks if huge).
          if (selectedFrags.length <= 8) {
            const ok = await encodeAndPredictSlice({
              gen,
              signal,
              audioBase64: uint8ArrayToBase64(new Uint8Array(assembled.buffer)),
              decodeStartSec: assembled.decodeStartSec,
              keepStartSec: coreStartSec,
              keepEndSec: null,
              isFinalPass: false,
              runHeadPredict: true,
            });
            if (!ok || isStale(gen, signal)) return false;
            for (const idx of run.indices) {
              mseEncodedFragStarts.add(Math.round(allFrags[idx].startSec * 10));
            }
          } else {
            // Re-slice large MSE WebM run in ~60s windows using original timestamps
            const chunkSize = 6;
            for (let s = 0; s < run.indices.length; s += chunkSize) {
              if (isStale(gen, signal)) return false;
              const sliceStartIdx = run.indices[s];
              const sliceEndIdx = run.indices[Math.min(run.indices.length - 1, s + chunkSize - 1)];
              const padL = sliceStartIdx > 0 ? sliceStartIdx - 1 : sliceStartIdx;
              const padR =
                sliceEndIdx + 1 < allFrags.length &&
                allFrags[sliceEndIdx + 1].startSec - allFrags[sliceEndIdx].startSec <= 15.0
                  ? sliceEndIdx + 1
                  : sliceEndIdx;
              const subFrags = allFrags.slice(padL, padR + 1);
              const subAssembled = assembleMseAudioWindow(track, subFrags);
              if (!subAssembled) continue;
              const hasMoreInRun = s + chunkSize < run.indices.length;
              const keepEndSec = hasMoreInRun ? allFrags[run.indices[s + chunkSize]].startSec : null;
              const ok = await encodeAndPredictSlice({
                gen,
                signal,
                audioBase64: uint8ArrayToBase64(new Uint8Array(subAssembled.buffer)),
                decodeStartSec: subAssembled.decodeStartSec,
                keepStartSec: allFrags[sliceStartIdx].startSec,
                keepEndSec,
                isFinalPass: false,
                runHeadPredict: true,
              });
              if (!ok || isStale(gen, signal)) return false;
              for (let k = s; k < Math.min(run.indices.length, s + chunkSize); k++) {
                mseEncodedFragStarts.add(Math.round(allFrags[run.indices[k]].startSec * 10));
              }
            }
          }
        } else {
          await processFmp4Buffer(assembled.buffer, gen, signal, coreStartSec, true);
          if (isStale(gen, signal)) return false;
          for (const idx of run.indices) {
            mseEncodedFragStarts.add(Math.round(allFrags[idx].startSec * 10));
          }
        }
        sniffer.pruneEncodedMseFragments(track.sourceBufferId, mseEncodedFragStarts);
        processedAny = true;
      }

      if (isStale(gen, signal)) return false;
      const dur = getEffectiveDuration();
      if (isFullMediaCovered(scannedRanges, dur)) {
        // Run a final unconstrained head pass so frontier-guarded edge segments are finalized
        if (filledMask) {
          await repredictFromMemory(gen);
          if (isStale(gen, signal)) return false;
        }
        reportStatus({
          phase: "ready",
          progress: 100,
          message: buildReadyMessage(dur, false),
        });
      } else {
        reportStatus({
          phase: "scanning_local",
          progress: computeScanProgress(dur),
          message: buildReadyMessage(dur, false),
        });
      }
      return processedAny;
    } catch (err) {
      if (err instanceof FatalInferenceError) {
        reportFatalInferenceError(err.message);
        return false;
      }
      return false;
    } finally {
      if (gen === generation) {
        isMseFlushRunning = false;
      }
      // If more MSE fragments arrived while this flush was encoding, schedule the next pass promptly
      if (
        mseFlushPending &&
        !isStale(gen, signal) &&
        !isPrefetchRunning &&
        !fatalErrorEncountered &&
        !isFullMediaCovered(scannedRanges, getEffectiveDuration())
      ) {
        mseFlushPending = false;
        clearMseFlushTimer();
        mseFlushTimer = window.setTimeout(() => {
          mseFlushTimer = null;
          void flushMseCapturedFragments(gen, signal).catch(() => undefined);
        }, 600);
      }
    }
  }

  /**
   * Tier 3: Non-destructive live `<video>`/`<audio>` PCM tap fallback.
   * Only binds AudioContext once media is actively playing so paused videos are never muted
   * by Chrome's suspended AudioContext autoplay policy.
   */
  async function startLiveCaptureFallback(
    mediaEl: HTMLMediaElement,
    gen: number,
    signal: AbortSignal
  ): Promise<void> {
    if (isStale(gen, signal) || fatalErrorEncountered) return;
    stopLiveCapture();
    currentMode = "live";

    const activateLiveSession = async (): Promise<void> => {
      if (isStale(gen, signal) || fatalErrorEncountered || isPrefetchRunning) return;
      if (isFullMediaCovered(scannedRanges, getEffectiveDuration())) return;

      reportStatus({
        phase: "listening_live",
        progress: computeScanProgress(getEffectiveDuration()),
        message: "Live local audio capture active...",
      });

      const session = new LiveAudioCaptureSession(mediaEl, {
        emitWindowSec: 12,
        overlapSec: 2,
        onPcmWindow: (win: LivePcmWindow) => {
          if (isStale(gen, signal) || fatalErrorEncountered || isPrefetchRunning) return;
          void encodeAndPredictSlice({
            gen,
            signal,
            pcmFloat32Base64: float32ArrayToBase64(win.pcm16k),
            pcmSampleRate: win.sampleRate,
            decodeStartSec: win.startSec,
            keepStartSec: win.startSec,
            keepEndSec: win.endSec,
            isFinalPass: false,
          })
            .then(() => {
              if (isStale(gen, signal)) return;
              const dur = getEffectiveDuration();
              reportStatus({
                phase: isFullMediaCovered(scannedRanges, dur) ? "ready" : "listening_live",
                progress: computeScanProgress(dur),
                message: `Live scanning (${computeScanProgress(dur)}%) · ${currentSegments.length} segments`,
              });
            })
            .catch((err) => {
              if (err instanceof FatalInferenceError) {
                reportFatalInferenceError(err.message);
              }
            });
        },
      });

      liveSession = session;
      await session.start();
    };

    if (mediaEl.paused) {
      reportStatus({
        phase: "idle",
        progress: computeScanProgress(getEffectiveDuration()),
        message: "Waiting for playback or audio stream...",
      });
      const onPlaying = () => {
        detachPendingPlayListener();
        void activateLiveSession().catch(() => undefined);
      };
      pendingPlayListenerEl = mediaEl;
      pendingPlayListenerFn = onPlaying;
      mediaEl.addEventListener("playing", onPlaying, { once: true });
      return;
    }

    await activateLiveSession();
  }

  /**
   * Schedule an autonomous bounded background retry for Tier 1 gap-filling when a partial scan
   * exited with unscanned ranges (works even while playback is paused with no new network events).
   */
  function scheduleGapRetryIfNeeded(genSnap: number, sigSnap: AbortSignal): void {
    if (
      !isEnabledForCurrentPage(currentSettings) ||
      !currentSettings.speculativePrefetch ||
      !currentMediaEl ||
      !currentMedia ||
      fatalErrorEncountered ||
      isStale(genSnap, sigSnap) ||
      gapRetryTimer !== null ||
      tier1GapRetries >= MAX_TIER1_GAP_RETRIES
    ) {
      return;
    }
    if (isFullMediaCovered(scannedRanges, getEffectiveDuration())) {
      return;
    }
    const directSrc = currentMediaEl.currentSrc || currentMediaEl.src || "";
    const hasDirectHttp = directSrc.startsWith("http://") || directSrc.startsWith("https://");
    if (!hasDirectHttp && sniffer.getRankedAudioCandidates().length === 0) {
      return;
    }

    const delayMs =
      TIER1_AUTO_GAP_RETRY_DELAYS_MS[
        Math.min(tier1GapRetries, TIER1_AUTO_GAP_RETRY_DELAYS_MS.length - 1)
      ];
    gapRetryTimer = window.setTimeout(() => {
      gapRetryTimer = null;
      if (
        isStale(genSnap, sigSnap) ||
        !currentMediaEl ||
        isPrefetchRunning ||
        fatalErrorEncountered ||
        isFullMediaCovered(scannedRanges, getEffectiveDuration())
      ) {
        return;
      }
      tier1GapRetries += 1;
      scheduleTier1Upgrade(genSnap, sigSnap);
    }, delayMs);
  }

  /**
   * Automatically upgrade to Tier 1 full-media prefetch when a new network audio URL is
   * discovered after initial page load (e.g., lazy-loaded player or deferred playback).
   */
  function scheduleTier1Upgrade(genSnap: number, sigSnap: AbortSignal): void {
    if (
      !isEnabledForCurrentPage(currentSettings) ||
      !currentSettings.speculativePrefetch ||
      !currentMediaEl ||
      !currentMedia ||
      isPrefetchRunning ||
      fatalErrorEncountered
    ) {
      return;
    }
    if (isFullMediaCovered(scannedRanges, getEffectiveDuration())) {
      return;
    }

    clearGapRetryTimer();
    clearUpgradePrefetchTimer();
    upgradePrefetchTimer = window.setTimeout(() => {
      upgradePrefetchTimer = null;
      if (isStale(genSnap, sigSnap) || !currentMediaEl || isPrefetchRunning || fatalErrorEncountered) {
        return;
      }
      if (isFullMediaCovered(scannedRanges, getEffectiveDuration())) return;

      stopLiveCapture();
      void trySpeculativePrefetch(currentMediaEl, genSnap, sigSnap)
        .then(async (ok) => {
          if (isStale(genSnap, sigSnap)) return;
          const dur = getEffectiveDuration();
          if (isFullMediaCovered(scannedRanges, dur)) {
            reportStatus({
              phase: "ready",
              progress: 100,
              message: buildReadyMessage(dur, false),
            });
            return;
          }
          // Flush any MSE chunks that arrived while Tier 1 was running
          if (mseFlushPending || sniffer.getPrimaryMseTrack()?.fragments.length) {
            await flushMseCapturedFragments(genSnap, sigSnap).catch(() => false);
            if (isStale(genSnap, sigSnap)) return;
            if (isFullMediaCovered(scannedRanges, getEffectiveDuration())) {
              return;
            }
          }
          if (ok) {
            const durAfter = getEffectiveDuration();
            reportStatus({
              phase: "scanning_local",
              progress: computeScanProgress(durAfter),
              message: buildReadyMessage(durAfter, false),
            });
          }
          scheduleGapRetryIfNeeded(genSnap, sigSnap);
        })
        .catch((err) => {
          if (isStale(genSnap, sigSnap)) return;
          if (err instanceof FatalInferenceError) {
            reportFatalInferenceError(err.message);
            return;
          }
          scheduleGapRetryIfNeeded(genSnap, sigSnap);
        });
    }, 350);
  }

  async function repredictFromMemory(expectedGen: number): Promise<void> {
    if (!currentMedia || !filledMask) return;
    const islands = findAllContiguousIslands(filledMask);
    if (islands.length === 0) return;

    const duration = getEffectiveDuration();
    let updatedSegments = [...currentSegments];
    let addedMs = 0;

    for (const island of islands) {
      if (expectedGen !== generation) return;
      const predResp = await sendRuntimeMessage<PredictSponsorHeadResponse>({
        type: "PREDICT_SPONSOR_HEAD",
        mediaKey: currentMediaKey,
        islandStartSec: island.start,
        islandEndSec: island.end,
        totalDuration: duration,
        sponsorThreshold: currentSettings.sponsorThreshold,
        otherThreshold: currentSettings.otherThreshold,
        backendPreference: getEffectiveBackendPreference(),
        pacing: getCurrentPacingHint(duration),
      });
      if (expectedGen !== generation || !predResp?.ok) continue;
      addedMs += predResp.elapsedMs ?? 0;
      const outside = updatedSegments.filter((seg) => {
        const mid = (seg.start + seg.end) / 2;
        return mid < island.start - 0.5 || mid > island.end + 0.5;
      });
      updatedSegments = mergeDiscoveredSegments(outside, predResp.segments ?? []);
    }

    if (expectedGen !== generation) return;
    currentSegments = updatedSegments;
    skipController.setSegments(currentSegments, duration, scannedRanges);
    await sendRuntimeMessage({
      type: "SAVE_LOCAL_SCAN_RESULT",
      media: { ...currentMedia, duration },
      segments: currentSegments,
      scannedRanges,
      addedElapsedMs: addedMs,
      addedAudioSec: 0,
      isFirstScanForVideo: false,
    });
    reportStatus({
      phase: "ready",
      progress: computeScanProgress(duration),
      message: buildReadyMessage(duration, false),
    });
  }

  function waitForSpaMediaSwap(
    prevEl: HTMLMediaElement,
    prevSrc: string,
    prevDur: number,
    prevMseSeq: number,
    prevTrackSigs: ReadonlySet<string>,
    timeoutMs: number,
    signal: AbortSignal
  ): Promise<{ mediaEl: HTMLMediaElement; swapped: boolean; domSwapped: boolean }> {
    const hasDurationSwapped = (el: HTMLMediaElement): boolean => {
      const d = Number.isFinite(el.duration) && el.duration > 0 ? el.duration : 0;
      return prevDur > 0 && d > 0 && Math.abs(d - prevDur) > 2.0;
    };
    const isDomMediaSwapped = (el: HTMLMediaElement): boolean => {
      if (!el.isConnected) return true;
      const active = findPrimaryMediaElement(document);
      if (active && active !== prevEl) return true;
      const target = active ?? el;
      const nextSrc = target.currentSrc || target.src || "";
      if (prevSrc && nextSrc && nextSrc !== prevSrc) return true;
      if (hasDurationSwapped(target)) return true;
      return false;
    };
    const hasNewStreamOrSource = (): boolean => {
      if (mseSourceCreatedSeq !== prevMseSeq) return true;
      for (const sig of sniffer.getObservedTrackSignatures()) {
        if (!prevTrackSigs.has(sig)) return true;
      }
      return false;
    };

    if (signal.aborted || (!prevSrc && prevDur <= 0)) {
      return Promise.resolve({ mediaEl: prevEl, swapped: false, domSwapped: false });
    }
    if (isDomMediaSwapped(prevEl)) {
      return Promise.resolve({
        mediaEl: findPrimaryMediaElement(document) ?? prevEl,
        swapped: true,
        domSwapped: true,
      });
    }

    return new Promise((resolve) => {
      let settled = false;
      let sawStreamSwap = hasNewStreamOrSource();
      let streamGraceTimer: number | null = null;

      const finish = (swapped: boolean, domSwapped: boolean) => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timer);
        if (streamGraceTimer !== null) {
          window.clearTimeout(streamGraceTimer);
          streamGraceTimer = null;
        }
        window.clearInterval(poll);
        signal.removeEventListener("abort", onAbort);
        prevEl.removeEventListener("emptied", onDomSwapEvent);
        prevEl.removeEventListener("loadstart", onMediaReset);
        prevEl.removeEventListener("loadedmetadata", onMetaReady);
        prevEl.removeEventListener("durationchange", onMetaReady);
        resolve({ mediaEl: findPrimaryMediaElement(document) ?? prevEl, swapped, domSwapped });
      };
      const armStreamGrace = () => {
        if (streamGraceTimer !== null) return;
        streamGraceTimer = window.setTimeout(() => {
          streamGraceTimer = null;
          finish(true, isDomMediaSwapped(prevEl));
        }, Math.min(1500, timeoutMs));
      };
      const onAbort = () => finish(false, false);
      const onDomSwapEvent = () => {
        finish(true, true);
      };
      const onMediaReset = () => {
        if (isDomMediaSwapped(prevEl)) {
          finish(true, true);
        } else if (hasNewStreamOrSource()) {
          sawStreamSwap = true;
          armStreamGrace();
        }
      };
      const onMetaReady = () => {
        const nextSrc = prevEl.currentSrc || prevEl.src || "";
        if (!prevEl.isConnected || (prevSrc && nextSrc !== prevSrc) || hasDurationSwapped(prevEl)) {
          finish(true, true);
        } else if (hasNewStreamOrSource()) {
          sawStreamSwap = true;
          armStreamGrace();
        }
      };
      const poll = window.setInterval(() => {
        if (isDomMediaSwapped(prevEl)) {
          finish(true, true);
          return;
        }
        if (!sawStreamSwap && hasNewStreamOrSource()) {
          sawStreamSwap = true;
          armStreamGrace();
        }
      }, 100);
      const timer = window.setTimeout(() => finish(sawStreamSwap, false), timeoutMs);
      if (sawStreamSwap) {
        armStreamGrace();
      }
      signal.addEventListener("abort", onAbort, { once: true });
      prevEl.addEventListener("emptied", onDomSwapEvent);
      prevEl.addEventListener("loadstart", onMediaReset);
      prevEl.addEventListener("loadedmetadata", onMetaReady);
      prevEl.addEventListener("durationchange", onMetaReady);
    });
  }

  async function analyzeCurrentMedia(options?: {
    forceRefresh?: boolean;
    afterSpaNavigation?: boolean;
  }): Promise<void> {
    if (batteryPaused) return;
    const forceRefresh = Boolean(options?.forceRefresh);
    const afterSpaNavigation = Boolean(options?.afterSpaNavigation);
    const initialMediaEl = findPrimaryMediaElement(document);
    if (!initialMediaEl) return;

    if (isPlatformAdBreakActive(initialMediaEl)) {
      wasAdBreakActive = true;
      skipController.setAdSuspended(true);
      reportStatus({
        phase: "detecting_media",
        message: "Waiting for ad break to finish...",
        segments: [],
        scannedRanges: [],
      });
      return;
    }

    const { gen, signal } = cancelActiveRun();
    isInitializingMedia = true;

    try {
      const settings = await loadSettings();
      await loadInitialBatteryPause(settings);
      if (isStale(gen, signal)) return;
      settingsLoaded = true;
      currentSettings = settings;

      if (!isEnabledForCurrentPage(settings)) {
        skipController.setSettings(toEffectiveSettings(settings));
        reportDisabled(settings, true);
        return;
      }
      const resumingFromBattery = currentPhase === "paused_on_battery";
      if (!resumingFromBattery) skipController.setSettings(settings);

      // After an SPA history transition, wait for the player to actually swap out the previous
      // video's MediaSource/src before reading duration/metadata so departing media never leaks.
      let mediaEl = initialMediaEl;
      let spaDomSwapped = !afterSpaNavigation;
      const prevSpaSrc = staleSpaVideoSrc;
      const prevSpaDur = staleSpaDuration;
      if (afterSpaNavigation && (staleSpaVideoSrc || staleSpaDuration > 0)) {
        reportStatus({
          phase: "detecting_media",
          message: "Waiting for next media...",
          segments: [],
          scannedRanges: [],
        });
        const swapRes = await waitForSpaMediaSwap(
          initialMediaEl,
          staleSpaVideoSrc,
          staleSpaDuration,
          staleSpaMseSourceSeq,
          pendingSpaPrevTracks,
          4500,
          signal
        );
        if (isStale(gen, signal)) return;
        mediaEl = swapRes.mediaEl;
        spaDomSwapped = swapRes.domSwapped;
        staleSpaVideoSrc = "";
        staleSpaDuration = 0;

        const savedPrevTracks = new Set(pendingSpaPrevTracks);
        const savedPrevMseIds = new Set(pendingSpaPrevMseIds);
        const savedTransitionAtMs = pendingSpaTransitionAtMs || Date.now();
        const savedPrevPageBase = pendingSpaPrevPageBase;
        pendingSpaPrevTracks.clear();
        pendingSpaPrevMseIds.clear();
        pendingSpaTransitionAtMs = 0;
        pendingSpaPrevPageBase = "";

        const nextSrcAfterWait = mediaEl.currentSrc || mediaEl.src || "";
        const srcDefinitelySwapped = Boolean(
          spaDomSwapped ||
            (prevSpaSrc && nextSrcAfterWait && nextSrcAfterWait !== prevSpaSrc) ||
            mseSourceCreatedSeq !== staleSpaMseSourceSeq
        );
        retireDepartingMediaTracks({
          departingTracks: savedPrevTracks,
          departingMseIds: savedPrevMseIds,
          prevPageBase: savedPrevPageBase,
          nextPageBase: buildCanonicalPageBase(window.location.href),
          transitionAtMs: savedTransitionAtMs,
          permanentlyRetireMseIds: srcDefinitelySwapped,
        });
      }

      if (isPlatformAdBreakActive(mediaEl)) {
        wasAdBreakActive = true;
        skipController.setAdSuspended(true);
        reportStatus({
          phase: "detecting_media",
          message: "Waiting for ad break to finish...",
          segments: [],
          scannedRanges: [],
        });
        return;
      }

      // Wait briefly for metadata so duration & canonical mediaKey stabilize before cache lookup
      await waitForMediaMetadata(mediaEl, 2500, signal);
      if (isStale(gen, signal)) return;

      const rawDur = Number.isFinite(mediaEl.duration) && mediaEl.duration > 0 ? mediaEl.duration : 0;
      const sourceUrl = mediaEl.currentSrc || mediaEl.src || undefined;
      const hasStaleSpaDuration =
        afterSpaNavigation &&
        !spaDomSwapped &&
        prevSpaDur > 5 &&
        Boolean(prevSpaSrc && sourceUrl === prevSpaSrc) &&
        Math.abs(rawDur - prevSpaDur) < 1.0;
      const dur = hasStaleSpaDuration ? 0 : rawDur;
      const mediaKey = buildGenericMediaKey(window.location.href, sourceUrl, dur);
      const pageBase = buildCanonicalPageBase(window.location.href);
      const isDurationRefinement =
        !forceRefresh &&
        pageBase === currentPageBase &&
        currentMediaKey === pageBase &&
        mediaKey.startsWith(`${pageBase}#d=`) &&
        scannedRanges.length > 0;
      const isNew = mediaKey !== currentMediaKey && !isDurationRefinement;

      if (isNew) {
        resetMediaState();
      }

      currentMediaEl = mediaEl;
      currentMediaKey = mediaKey;
      currentPageBase = pageBase;
      currentPathname = window.location.pathname;
      currentMediaDuration = dur;
      activeMediaBoundMseSeq = mseSourceCreatedSeq;
      mediaEndedSinceActive = false;
      mediaSwapBaseline = null;
      for (const id of sniffer.getObservedMseTrackIds()) {
        if (!retiredMseTrackIds.has(id)) {
          activeMediaMseIds.add(id);
        }
      }
      attachMediaLifecycleListeners(mediaEl);

      const rawPlayhead = Number.isFinite(mediaEl.currentTime) ? mediaEl.currentTime : 0;
      const isStaleSpaPlayhead =
        afterSpaNavigation &&
        staleSpaCurrentTime > 5 &&
        (mediaEl.readyState < 2 || !spaDomSwapped) &&
        Math.abs(rawPlayhead - staleSpaCurrentTime) < 1.5;
      latestPlaybackTime = isStaleSpaPlayhead ? 0 : rawPlayhead;
      if (!isStaleSpaPlayhead) {
        staleSpaCurrentTime = 0;
      }
      currentMedia = {
        mediaKey,
        pageUrl: window.location.href,
        sourceUrl,
        hostname: window.location.hostname,
        title: getCleanPageTitle(),
        duration: dur,
      };
      skipController.setMedia(mediaEl, mediaKey);
      if (resumingFromBattery) skipController.setSettings(settings);
      skipController.setPlaybackMonitor((time) => {
        latestPlaybackTime = time;
      });

      if (forceRefresh) {
        await sendRuntimeMessage({ type: "CLEAR_VIDEO_CACHE", mediaKey });
        await sendRuntimeMessage({ type: "CLEAR_OFFSCREEN_VIDEO_CACHE", mediaKey });
        if (isStale(gen, signal)) return;
        resetMediaState();
        const primaryMse = sniffer.getPrimaryMseTrack();
        if (primaryMse) {
          sniffer.retainOnlyMseTrack(primaryMse.sourceBufferId);
        }
        skipController.setSegments([], dur, []);
      } else {
        const cached = await sendRuntimeMessage<GetCachedSegmentsResponse>({
          type: "GET_CACHED_SEGMENTS",
          mediaKey,
        });
        if (isStale(gen, signal)) return;

        if (cached?.ok && Array.isArray(cached.segments)) {
          const clampDur = dur > 0 ? dur : Infinity;
          currentSegments = cached.segments;
          scannedRanges = mergeTimeRanges(cached.scannedRanges ?? [], clampDur);
          videoElapsedMs = cached.videoElapsedMs ?? 0;
          fromCache = true;
          hasRecordedFirstScan = scannedRanges.length > 0;
          currentMode = "cache";
          skipController.setSegments(currentSegments, dur, scannedRanges);

          if (isFullMediaCovered(scannedRanges, dur)) {
            reportStatus({
              phase: "ready",
              progress: 100,
              fromCache: true,
              message: buildReadyMessage(dur, true),
            });
            return;
          }
        }
      }

      if (!settings.autoAnalyzeOnOpen && !forceRefresh) {
        reportStatus({
          phase: "idle",
          message: "Ready to scan (click Re-scan in popup)",
        });
        return;
      }

      const modelInfo = await sendRuntimeMessage<GetModelInfoResponse>({ type: "GET_MODEL_INFO" });
      if (isStale(gen, signal)) return;
      if (modelInfo?.activeBackend && modelInfo.activeBackend !== "unknown") {
        activeBackend = modelInfo.activeBackend;
      }
      if (!modelInfo?.ok || !modelInfo.encoderLoaded || !modelInfo.headLoaded) {
        reportStatus({
          phase: "loading_model",
          message: "Loading local ONNX model...",
        });
      }

      fromCache = false;

      // Wait briefly for initial media network requests or MSE audio init chunks on blob: MSE players
      const hasDirectHttpSrc = Boolean(
        sourceUrl && (sourceUrl.startsWith("http://") || sourceUrl.startsWith("https://"))
      );
      if (!hasDirectHttpSrc && sniffer.getRankedAudioCandidates().length === 0) {
        reportStatus({
          phase: "detecting_media",
          message: "Waiting for audio stream...",
        });
        await waitForStreamSignal(4500, signal);
        if (isStale(gen, signal)) return;
      }

      // Brief grace window (350ms) so both audio+video requests & MSE init chunk arrive together,
      // letting MSE size correlation identify the audio stream on the very first probe.
      if (!hasDirectHttpSrc && sniffer.getRankedAudioCandidates().length > 0) {
        const topCand = sniffer.getRankedAudioCandidates()[0];
        if (topCand.verdict === "unknown" && topCand.mseSizeMatches === 0 && topCand.score < 400) {
          await sleepAbortable(350, signal);
          if (isStale(gen, signal)) return;
        }
      }

      // Release initialization guard now that currentMediaKey & stream waiting are settled,
      // right before launching Tier 1 / Tier 2 / Tier 3 acquisition.
      isInitializingMedia = false;

      // Tier 1: Speculative prefetch / direct audio stream
      const prefetched = await trySpeculativePrefetch(mediaEl, gen, signal);
      if (isStale(gen, signal)) return;

      const latestDur = getEffectiveDuration();
      if (prefetched && isFullMediaCovered(scannedRanges, latestDur)) {
        reportStatus({
          phase: "ready",
          progress: 100,
          message: buildReadyMessage(latestDur, false),
        });
        return;
      }

      // Tier 2: Flush any passively captured MSE audio fragments
      const flushedMse = await flushMseCapturedFragments(gen, signal);
      if (isStale(gen, signal) || fatalErrorEncountered) return;

      if (flushedMse && isFullMediaCovered(scannedRanges, getEffectiveDuration())) {
        reportStatus({
          phase: "ready",
          progress: 100,
          message: buildReadyMessage(getEffectiveDuration(), false),
        });
        return;
      }

      // If MSE track is actively receiving fragments (or Tier 1 scanned partially), stay in
      // MSE/prefetch mode and let incremental flushes / Tier 1 upgrades complete without
      // attaching a Web Audio graph to the media element.
      const mseTrack = sniffer.getPrimaryMseTrack();
      if (prefetched || flushedMse || (mseTrack && (mseTrack.initSegment || mseTrack.fragments.length > 0))) {
        const durNow = getEffectiveDuration();
        reportStatus({
          phase: "scanning_local",
          progress: computeScanProgress(durNow),
          message: buildReadyMessage(durNow, false),
        });
        scheduleGapRetryIfNeeded(gen, signal);
        return;
      }

      // Tier 3: Live non-destructive AudioContext capture fallback (only when Tier 1 & 2 unavailable)
      await startLiveCaptureFallback(mediaEl, gen, signal);
    } catch (err) {
      if (isStale(gen, signal)) return;
      if (err instanceof DOMException && err.name === "AbortError") return;
      const msg = err instanceof Error ? err.message : String(err);
      if (err instanceof FatalInferenceError || isFatalModelErrorMessage(msg)) {
        reportFatalInferenceError(msg);
        return;
      }
      reportStatus({
        phase: "error",
        message: "Local scan failed",
        error: msg,
      });
    } finally {
      if (gen === generation) {
        isInitializingMedia = false;
      }
    }
  }

  const urlChangeDebouncer = new UrlChangeDebouncer<PreNavSnapshot>({
    delayMs: URL_CHANGE_DEBOUNCE_MS,
    captureSnapshot: () => mediaSwapBaseline ?? captureCurrentNavSnapshot(),
    onSettled: (burst) => {
      checkMediaPresence(burst.method, burst.snapshot);
    },
  });

  // Listen for MAIN-world generic media hook messages
  window.addEventListener("message", (event: MessageEvent) => {
    if (event.source !== window || !event.data || typeof event.data !== "object") return;
    const data = event.data as Record<string, unknown>;
    if (data.channel !== MEDIA_HOOK_CHANNEL) return;

    if (data.kind === "URL_CHANGED") {
      const method: UrlNavTrigger = data.method === "replaceState" ? "replaceState" : "pushState";
      clearInPlaceSwapTimer();
      if (currentMediaKey && buildCanonicalPageBase(window.location.href) !== currentPageBase) {
        skipController.setNavigationSuspended(true);
      }
      // Debounce rapid URL transition bursts (e.g. pushState followed by replaceState query
      // cleanup) while preserving the pre-burst track/MSE snapshot from the first event.
      urlChangeDebouncer.schedule(method);
      return;
    }

    if (data.kind === "MSE_AUDIO_SOURCE_CREATED") {
      mseSourceCreatedSeq += 1;
      return;
    }

    if (data.kind === "NETWORK_AUDIO_URL" && typeof data.url === "string") {
      if (settingsLoaded && !isEnabledForCurrentPage(currentSettings)) {
        return;
      }
      // Avoid polluting sniffer with short pre-roll ad audio streams
      if (isPlatformAdBreakActive(currentMediaEl ?? findPrimaryMediaElement(document))) {
        return;
      }
      const reqRange = String(data.requestRange ?? "");
      const observedAt = Number(data.timestamp ?? Date.now());
      const requestStartedAt = Number(data.requestStartedAt ?? observedAt);
      const signature = deriveTrackSignature(data.url);
      const retiredEntry = retiredTrackSignatures.get(signature);
      if (retiredEntry) {
        if (
          isRetiredTrackRequestStale({
            entry: retiredEntry,
            currentPageBase: buildCanonicalPageBase(window.location.href),
            url: data.url,
            requestRange: reqRange,
            requestStartedAt,
          })
        ) {
          return;
        }
        retiredTrackSignatures.delete(signature);
      }

      const rec = sniffer.recordNetworkAudio({
        url: data.url,
        contentType: String(data.contentType ?? ""),
        requestRange: reqRange,
        contentRange: String(data.contentRange ?? ""),
        contentLength: Number(data.contentLength ?? 0),
        acceptRanges: String(data.acceptRanges ?? ""),
        status: Number(data.status ?? 0),
        observedAt,
        requestStartedAt,
      });
      notifyStreamArrival();

      // Never launch a concurrent Tier-1 upgrade against the departing video while a URL
      // transition is debouncing, `<video>` has already emptied, or `analyzeCurrentMedia` is
      // still initializing the next media session.
      if (urlChangeDebouncer.hasPending() || isInitializingMedia || mediaSwapBaseline !== null) {
        return;
      }

      // If we previously fell back to MSE/Live/Idle because no audio URL had arrived yet,
      // or an earlier Tier 1 pass exited with unscanned gaps, schedule a Tier 1 upgrade/gap-fill.
      const canRetryGaps =
        tier1GapRetries < MAX_TIER1_GAP_RETRIES &&
        lastTier1AttemptAt > 0 &&
        Date.now() - lastTier1AttemptAt >= TIER1_GAP_RETRY_COOLDOWN_MS;
      if (
        (rec.isNewGroup || rec.isNewMirror || canRetryGaps) &&
        currentMedia &&
        activeAbortController &&
        !isPrefetchRunning &&
        !fatalErrorEncountered &&
        currentSettings.autoAnalyzeOnOpen &&
        !isFullMediaCovered(scannedRanges, getEffectiveDuration())
      ) {
        if (!rec.isNewGroup && !rec.isNewMirror && canRetryGaps) {
          tier1GapRetries += 1;
        }
        scheduleTier1Upgrade(generation, activeAbortController.signal);
      }
    } else if (
      data.kind === "MSE_AUDIO_CHUNK" &&
      data.buffer instanceof ArrayBuffer &&
      typeof data.sourceBufferId === "number"
    ) {
      if (settingsLoaded && !isEnabledForCurrentPage(currentSettings)) {
        return;
      }
      if (retiredMseTrackIds.has(data.sourceBufferId)) {
        return;
      }
      if (isPlatformAdBreakActive(currentMediaEl ?? findPrimaryMediaElement(document))) {
        return;
      }
      const res = sniffer.recordMseChunk(
        data.sourceBufferId,
        String(data.mimeType ?? "audio/mp4"),
        new Uint8Array(data.buffer)
      );
      if (res.hasInit || res.addedFragments > 0) {
        notifyStreamArrival();
      }
      if (urlChangeDebouncer.hasPending() || isInitializingMedia || mediaSwapBaseline !== null) {
        return;
      }
      if (
        res.addedFragments > 0 &&
        currentMedia &&
        activeAbortController &&
        !fatalErrorEncountered &&
        !isFullMediaCovered(scannedRanges, getEffectiveDuration())
      ) {
        if (isPrefetchRunning || isMseFlushRunning) {
          mseFlushPending = true;
        } else {
          clearMseFlushTimer();
          const genSnap = generation;
          const sigSnap = activeAbortController.signal;
          mseFlushTimer = window.setTimeout(() => {
            mseFlushTimer = null;
            void flushMseCapturedFragments(genSnap, sigSnap).catch(() => undefined);
          }, 900);
        }
      }
    }
  });

  // Listen for Popup / Background commands
  chrome.runtime.onMessage.addListener(
    (message: TriggerContentActionRequest | BatteryPauseChanged, _sender, sendResponse) => {
      if (!message || typeof message !== "object" || !("type" in message)) return false;

      switch (message.type) {
        case "BATTERY_PAUSE_CHANGED":
          setBatteryPaused(message.paused);
          return false;

        case "TRIGGER_REANALYZE":
          void analyzeCurrentMedia({ forceRefresh: message.forceRefresh ?? true });
          sendResponse({ ok: true });
          return false;

        case "SEEK_TO_TIME":
          if (!batteryPaused && typeof message.time === "number" && Number.isFinite(message.time)) {
            skipController.seekTo(message.time);
          }
          sendResponse({ ok: true });
          return false;

        case "SETTINGS_UPDATED":
          void (async () => {
            const next = message.settings ?? (await loadSettings());
            await loadInitialBatteryPause(next);
            const prevEffectiveEnabled = isEnabledForCurrentPage(currentSettings);
            const prevSponsorTh = currentSettings.sponsorThreshold;
            const prevOtherTh = currentSettings.otherThreshold;
            settingsLoaded = true;
            currentSettings = next;
            notifyScanControlChange();
            const nextEffectiveEnabled = isEnabledForCurrentPage(next);
            if (!nextEffectiveEnabled || currentPhase !== "paused_on_battery") {
              skipController.setSettings(toEffectiveSettings(next));
            }

            if (!nextEffectiveEnabled) {
              cancelActiveRun();
              reportDisabled(next);
            } else if (!prevEffectiveEnabled && (
              currentPhase === "disabled" || currentPhase === "paused_on_battery" || !currentMediaKey
            )) {
              void analyzeCurrentMedia({ forceRefresh: false });
            } else if (
              !isPrefetchRunning &&
              !isMseFlushRunning &&
              (prevSponsorTh !== next.sponsorThreshold || prevOtherTh !== next.otherThreshold) &&
              filledMask
            ) {
              void repredictFromMemory(generation).catch(() => undefined);
            }
            sendResponse({ ok: true });
          })();
          return true;

        default:
          return false;
      }
    }
  );

  // Generic SPA navigation + media element discovery loop
  function checkMediaPresence(
    navTrigger?: UrlNavTrigger,
    preNavSnapshot?: PreNavSnapshot
  ): void {
    if (!settingsLoaded || !isEnabledForCurrentPage(currentSettings)) {
      return;
    }

    // While a URL-change debounce burst is settling, let the debounced callback handle the
    // settled URL so the 1s poll timer never preempts a pushState/replaceState sequence.
    if (!navTrigger && urlChangeDebouncer.hasPending()) {
      return;
    }

    const nextPageBase = buildCanonicalPageBase(window.location.href);
    const nextPathname = window.location.pathname;
    const rawPageChanged = nextPageBase !== currentPageBase;

    // Do not interrupt an in-flight media initialization / SPA swap wait or pending
    // loadedmetadata-to-pushState grace window on the 1s poll timer.
    if (!navTrigger && !rawPageChanged && (isInitializingMedia || inPlaceSwapTimer !== null)) {
      return;
    }

    // Route poll-discovered URL changes through the same debouncer so a poll tick never
    // races ahead of an imminent `URL_CHANGED (replaceState)` message and resets active scans.
    if (!navTrigger && rawPageChanged && currentMediaKey) {
      skipController.setNavigationSuspended(true);
      urlChangeDebouncer.schedule("poll");
      return;
    }

    const primary = findPrimaryMediaElement(document);

    // Treat `history.replaceState` on the same pathname as benign URL canonicalization ONLY
    // when every media-unchanged signal agrees (no emptied/src swap, no new MSE source, no
    // duration jump, no new observed track).
    let pageChanged = rawPageChanged;
    if (rawPageChanged && currentMediaKey) {
      const curSrc = primary ? primary.currentSrc || primary.src || "" : "";
      const durNow = primary && Number.isFinite(primary.duration) && primary.duration > 0 ? primary.duration : 0;
      const preTracks = preNavSnapshot?.tracks;
      const hasNewObservedTrack = preTracks
        ? sniffer.getObservedTrackSignatures().some((sig) => !preTracks.has(sig))
        : false;
      const benignReplace = shouldTreatReplaceStateAsBenign({
        navTrigger,
        prevPathname: currentPathname,
        nextPathname,
        sameMediaElement: Boolean(primary && primary === currentMediaEl),
        hasCurrentMediaKey: Boolean(currentMediaKey),
        mediaSwapDetected: mediaSwapBaseline !== null,
        prevVideoSrc: preNavSnapshot?.videoSrc ?? (currentMedia?.sourceUrl ?? ""),
        currentVideoSrc: curSrc,
        prevDuration: preNavSnapshot?.duration ?? currentMediaDuration,
        currentDuration: durNow,
        preNavMseSeq: preNavSnapshot?.mseSeq ?? mseSourceCreatedSeq,
        currentMseSeq: mseSourceCreatedSeq,
        hasNewObservedTrack,
        wasEnded: Boolean(preNavSnapshot?.ended || mediaEndedSinceActive || primary?.ended),
      });
      if (benignReplace) {
        currentPageBase = nextPageBase;
        skipController.setNavigationSuspended(false);
        pageChanged = false;
      }
    }

    if (pageChanged) {
      const prevPageBase = currentPageBase;
      currentPageBase = nextPageBase;
      currentPathname = nextPathname;

      const hadBaseline = mediaSwapBaseline !== null;
      const snap = mediaSwapBaseline ?? preNavSnapshot ?? captureCurrentNavSnapshot();
      const curSrcNow = primary ? primary.currentSrc || primary.src || "" : "";
      const srcAlreadySwapped = Boolean(
        snap.videoSrc && curSrcNow && curSrcNow !== snap.videoSrc
      );
      const wasPreSwapped = Boolean(
        !hadBaseline && (navTrigger === "poll" || srcAlreadySwapped)
      );

      const departingTracks = selectDepartingTrackSignatures({
        preNavTracks: snap.tracks,
        usedByPrevVideo: activeMediaUsedTracks,
        getTrackFirstObservedAt: (sig) => sniffer.getTrackFirstObservedAt(sig),
        transitionAtMs: snap.timestampMs,
        wasPreSwapped,
      });
      const departingMseIds = new Set<number>(activeMediaMseIds);
      if (!wasPreSwapped || departingMseIds.size === 0) {
        for (const id of snap.mseIds) {
          departingMseIds.add(id);
        }
      }

      pendingSpaPrevTracks = departingTracks;
      pendingSpaPrevMseIds = departingMseIds;
      pendingSpaTransitionAtMs = snap.timestampMs;
      pendingSpaPrevPageBase = prevPageBase;
      staleSpaMseSourceSeq = snap.mseSeq;
      staleSpaVideoSrc = snap.videoSrc;
      staleSpaDuration = snap.duration;
      staleSpaCurrentTime = snap.currentTime;
      mediaSwapBaseline = null;

      // Immediately abort the departing video's scan, clear SkipController, and evict/retire
      // its audio tracks so neither stale segments nor stale audio can leak into the next video.
      cancelActiveRun();
      retireDepartingMediaTracks({
        departingTracks: pendingSpaPrevTracks,
        departingMseIds: pendingSpaPrevMseIds,
        prevPageBase,
        nextPageBase,
        transitionAtMs: pendingSpaTransitionAtMs,
        permanentlyRetireMseIds: Boolean(
          srcAlreadySwapped || mseSourceCreatedSeq !== staleSpaMseSourceSeq
        ),
      });
      skipController.resetForNavigation();
      resetMediaState();
      currentMedia = null;
      currentMediaKey = "";
      currentMediaDuration = 0;
    } else if (navTrigger && currentMediaKey) {
      skipController.setNavigationSuspended(false);
    }

    if (!primary) {
      if (pageChanged) {
        detachMediaLifecycleListeners();
        sniffer.reset();
        retiredMseTrackIds.clear();
        currentMediaEl = null;
        wasAdBreakActive = false;
        skipController.setAdSuspended(false);
        skipController.resetForNavigation();
      }
      return;
    }

    // Platform ad-break protection (e.g. YouTube pre-roll / mid-roll ads sharing `<video>`):
    // suspend skipping & overlays while an ad plays, and never wipe main video state because
    // of the ad's short duration.
    const adActiveNow = isPlatformAdBreakActive(primary);
    if (adActiveNow) {
      if (!wasAdBreakActive) {
        wasAdBreakActive = true;
        skipController.setAdSuspended(true);
      }
      return;
    }
    if (wasAdBreakActive) {
      wasAdBreakActive = false;
      skipController.setAdSuspended(false);
      if (!currentMediaKey) {
        sniffer.clearMseTracks();
        void analyzeCurrentMedia({ forceRefresh: false });
        return;
      }
    }

    const dur = Number.isFinite(primary.duration) && primary.duration > 0 ? primary.duration : 0;
    const src = primary.currentSrc || primary.src || undefined;

    // Wait for player to bind a media source or metadata before launching initial scan
    if (!pageChanged && !currentMediaKey && !src && dur <= 0 && primary.readyState === 0) {
      return;
    }

    if (pageChanged || !currentMediaKey || currentPhase === "paused_on_battery") {
      void analyzeCurrentMedia({ forceRefresh: false, afterSpaNavigation: pageChanged });
      return;
    }

    const directSrcChanged =
      Boolean(src && !src.startsWith("blob:") && !src.startsWith("data:")) &&
      src !== currentMedia?.sourceUrl;
    const majorDurationChange =
      dur > 5 && currentMediaDuration > 5 && Math.abs(dur - currentMediaDuration) > 3.5;
    const blobSrcChangedAfterEnd =
      Boolean(src && src.startsWith("blob:") && currentMedia?.sourceUrl && src !== currentMedia.sourceUrl) &&
      (mediaEndedSinceActive ||
        (latestPlaybackTime > 10 &&
          primary.currentTime < 2 &&
          mseSourceCreatedSeq > activeMediaBoundMseSeq));

    const handleInPlaceMediaSwitch = (): void => {
      const hadBaseline = mediaSwapBaseline !== null;
      const snap = mediaSwapBaseline ?? captureCurrentNavSnapshot();
      const departingTracks = selectDepartingTrackSignatures({
        preNavTracks: snap.tracks,
        usedByPrevVideo: activeMediaUsedTracks,
        getTrackFirstObservedAt: (sig) => sniffer.getTrackFirstObservedAt(sig),
        transitionAtMs: snap.timestampMs,
        wasPreSwapped: !hadBaseline,
      });
      const departingMseIds = new Set<number>(activeMediaMseIds);
      if (departingMseIds.size === 0 || hadBaseline) {
        for (const id of snap.mseIds) {
          departingMseIds.add(id);
        }
      }
      mediaSwapBaseline = null;
      cancelActiveRun();
      retireDepartingMediaTracks({
        departingTracks,
        departingMseIds,
        prevPageBase: "",
        nextPageBase: "",
        transitionAtMs: snap.timestampMs,
        permanentlyRetireMseIds: true,
      });
      skipController.resetForNavigation();
      resetMediaState();
      currentMedia = null;
      currentMediaKey = "";
      currentMediaDuration = 0;
      void analyzeCurrentMedia({ forceRefresh: false });
    };

    // If the player re-mounted its <video> element on the exact same page/video (common during
    // framework hydration or fullscreen transitions), seamlessly re-attach without wiping scan state!
    if (primary !== currentMediaEl) {
      if (directSrcChanged || majorDurationChange || blobSrcChangedAfterEnd) {
        handleInPlaceMediaSwitch();
        return;
      }
      currentMediaEl = primary;
      attachMediaLifecycleListeners(primary);
      if (dur > 0 && currentMediaDuration === 0) {
        currentMediaDuration = dur;
        if (currentMedia) currentMedia = { ...currentMedia, duration: dur };
      }
      skipController.setMedia(primary, currentMediaKey);
      skipController.setSegments(currentSegments, getEffectiveDuration(), scannedRanges);
      return;
    }

    // Same <video> element on the same canonical page URL:
    // Ignore minor duration refinements (e.g. 0 -> actual or ±3.5s DASH manifest jitter)
    // so an active scan is never aborted mid-flight.
    if (dur > 0 && currentMediaDuration === 0 && !directSrcChanged && !blobSrcChangedAfterEnd) {
      currentMediaDuration = dur;
      if (currentMedia) {
        currentMedia = { ...currentMedia, duration: dur };
      }
      return;
    }

    if (directSrcChanged || majorDurationChange || blobSrcChangedAfterEnd) {
      handleInPlaceMediaSwitch();
    }
  }

  const onBrowserHistoryNav = () => {
    clearInPlaceSwapTimer();
    if (currentMediaKey && buildCanonicalPageBase(window.location.href) !== currentPageBase) {
      skipController.setNavigationSuspended(true);
    }
    urlChangeDebouncer.schedule("pushState");
  };
  window.addEventListener("popstate", onBrowserHistoryNav);
  window.addEventListener("hashchange", onBrowserHistoryNav);

  const start = (): void => {
    void loadSettings()
      .then(async (settings) => {
        currentSettings = settings;
        await loadInitialBatteryPause(settings);
        skipController.setSettings(toEffectiveSettings(settings));
        if (batteryPaused) reportDisabled(settings);
      })
      .catch(() => undefined)
      .finally(() => {
        settingsLoaded = true;
        checkMediaPresence();
        if (mediaPollTimer === null) {
          mediaPollTimer = window.setInterval(() => checkMediaPresence(), 1000);
        }
      });
  };

  window.addEventListener("beforeunload", () => {
    urlChangeDebouncer.cancel();
    clearInPlaceSwapTimer();
    detachMediaLifecycleListeners();
    if (mediaPollTimer !== null) {
      window.clearInterval(mediaPollTimer);
    }
    stopLiveCapture();
    skipController.destroy();
  });

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start, { once: true });
  } else {
    start();
  }
}

bootstrap();
