import { mergeDiscoveredSegments, mergeTimeRanges } from "../core/scan-window";
import { uint8ArrayToBase64 } from "../core/wav";
import { BATTERY_PAUSE_MESSAGE } from "../shared/messages";
import type {
  BatteryPauseState,
  ClearOffscreenVideoCacheRequest,
  ClearVideoCacheRequest,
  EncodeAudioBatchRequest,
  EncodeAudioBatchResponse,
  GetCachedSegmentsRequest,
  GetCachedSegmentsResponse,
  GetModelInfoRequest,
  GetModelInfoResponse,
  GetTabStatusRequest,
  GetTabStatusResponse,
  GetUsageStatsResponse,
  PredictSponsorHeadRequest,
  PredictSponsorHeadResponse,
  PrefetchMediaRequest,
  PrefetchMediaResponse,
  RecordSkippedTimeRequest,
  ReloadSponsorHeadRequest,
  ReloadSponsorHeadResponse,
  ReportStatusRequest,
  RuntimeRequest,
  SaveLocalScanResultRequest,
  SaveLocalScanResultResponse,
  SyncSiteScriptsRequest,
  SyncSiteScriptsResponse,
} from "../shared/messages";
import {
  addEnabledSite,
  buildMatchPatternsForHostnames,
  extractSupportedHostname,
  isDefaultEnabledSite,
  isSiteEnabled,
  normalizeHostname,
} from "../shared/site-access";
import {
  clearSegmentCache,
  createEmptyLocalStats,
  getCachedResult,
  loadCustomSponsorHead,
  loadSettings,
  loadUsageStats,
  removeCachedResult,
  resetUsageStats,
  saveSettings,
  saveUsageStats,
  setCachedResult,
  SETTINGS_KEY,
} from "../shared/storage";
import type {
  AnalysisStatus,
  CustomHeadInfo,
  ExtensionSettings,
  LocalUsageStats,
  SponsorSegment,
  TimeRange,
} from "../shared/types";
import { IS_FIREFOX } from "../shared/platform";
import {
  closeInferenceHost,
  forwardToOffscreen,
  hasOffscreenDocument,
  isOffscreenHostUrl,
} from "#offscreen-host";

const DEFAULT_PREFETCH_MAX_BYTES = 16 * 1024 * 1024;

/** A power-preference change only takes effect when the inference host is rebuilt:
 *  Chromium pins its WebGPU adapter when the offscreen document is created. */
async function recycleOffscreenForPowerPreference(): Promise<void> {
  if (!(await hasOffscreenDocument())) return;
  await closeInferenceHost();
  const settings = await loadSettings();
  if (settings.pauseOnBattery) {
    void syncBatteryPauseSetting();
  }
}
const CUSTOM_SITE_MAIN_SCRIPT_ID = "ssn-custom-sites-main";
const CUSTOM_SITE_CONTENT_SCRIPT_ID = "ssn-custom-sites-content";
const CUSTOM_SITE_SCRIPT_IDS = [CUSTOM_SITE_MAIN_SCRIPT_ID, CUSTOM_SITE_CONTENT_SCRIPT_ID];

const tabStatusMap = new Map<number, AnalysisStatus>();

chrome.tabs.onRemoved.addListener((tabId) => {
  tabStatusMap.delete(tabId);
});

let statsQueue: Promise<unknown> = Promise.resolve();
let cacheQueue: Promise<unknown> = Promise.resolve();
let siteScriptSyncQueue: Promise<unknown> = Promise.resolve();

function enqueueSiteScriptSync<T>(fn: () => Promise<T>): Promise<T> {
  const next = siteScriptSyncQueue.then(fn);
  siteScriptSyncQueue = next.catch(() => undefined);
  return next;
}

function sameStringList(a: readonly string[] | undefined, b: readonly string[]): boolean {
  if (!a || a.length !== b.length) return false;
  const sortedA = [...a].sort();
  const sortedB = [...b].sort();
  for (let i = 0; i < sortedA.length; i++) {
    if (sortedA[i] !== sortedB[i]) return false;
  }
  return true;
}

async function filterGrantedMatchPatterns(patterns: readonly string[]): Promise<string[]> {
  if (!chrome.permissions?.contains) {
    return [...patterns];
  }
  const granted: string[] = [];
  for (const pattern of patterns) {
    try {
      const hasPerm = await chrome.permissions.contains({ origins: [pattern] });
      if (hasPerm) {
        granted.push(pattern);
      }
    } catch {
      // Ignore invalid or unsupported pattern
    }
  }
  return granted;
}

function extractCustomHostsFromOrigins(origins: readonly string[] | undefined): string[] {
  if (!Array.isArray(origins)) return [];
  const hosts = new Set<string>();
  for (const origin of origins) {
    if (typeof origin !== "string") continue;
    const match = origin.match(/^https?:\/\/([^/*]+)\//i);
    if (!match) continue;
    const host = normalizeHostname(match[1]);
    if (!host || host.includes("*") || isDefaultEnabledSite(host)) continue;
    hosts.add(host);
  }
  return Array.from(hosts);
}

async function syncCustomSiteScripts(explicitSites?: readonly string[]): Promise<void> {
  return enqueueSiteScriptSync(async () => {
    const sites = explicitSites ?? (await loadSettings()).enabledSites;
    const rawMatches = buildMatchPatternsForHostnames(sites);
    const matches = await filterGrantedMatchPatterns(rawMatches);

    // Clear cached tab status & badges for tabs whose hostname is no longer enabled
    for (const [tabId, status] of Array.from(tabStatusMap.entries())) {
      if (status.hostname && !isSiteEnabled(status.hostname, sites)) {
        tabStatusMap.delete(tabId);
        void chrome.action.setBadgeText({ tabId, text: "" }).catch(() => undefined);
      }
    }

    if (!chrome.scripting?.getRegisteredContentScripts) {
      return;
    }

    try {
      const existing = await chrome.scripting.getRegisteredContentScripts({
        ids: CUSTOM_SITE_SCRIPT_IDS,
      });

      if (matches.length === 0) {
        if (existing.length > 0) {
          await chrome.scripting.unregisterContentScripts({
            ids: existing.map((s) => s.id),
          });
        }
        return;
      }

      const existingMain = existing.find((s) => s.id === CUSTOM_SITE_MAIN_SCRIPT_ID);
      const existingContent = existing.find((s) => s.id === CUSTOM_SITE_CONTENT_SCRIPT_ID);
      if (
        existingMain &&
        existingContent &&
        sameStringList(existingMain.matches, matches) &&
        sameStringList(existingContent.matches, matches)
      ) {
        return;
      }

      if (existing.length > 0) {
        await chrome.scripting.unregisterContentScripts({
          ids: existing.map((s) => s.id),
        });
      }

      await chrome.scripting.registerContentScripts([
        {
          id: CUSTOM_SITE_MAIN_SCRIPT_ID,
          matches,
          js: ["injected.js"],
          world: "MAIN",
          runAt: "document_start",
          ...(IS_FIREFOX ? {} : { persistAcrossSessions: true }),
        },
        {
          id: CUSTOM_SITE_CONTENT_SCRIPT_ID,
          matches,
          js: ["content.js"],
          css: ["content.css"],
          world: "ISOLATED",
          runAt: "document_start",
          ...(IS_FIREFOX ? {} : { persistAcrossSessions: true }),
        },
      ]);
    } catch (err) {
      console.warn("[SponsorSkipperNet] Failed to sync custom site scripts:", err);
    }
  });
}

async function tabRespondsToSettings(tabId: number, settings: Awaited<ReturnType<typeof loadSettings>>): Promise<boolean> {
  try {
    await chrome.tabs.sendMessage(tabId, { type: "SETTINGS_UPDATED", settings });
    return true;
  } catch {
    return false;
  }
}

async function injectScriptsIntoTab(tabId: number): Promise<boolean> {
  if (!chrome.scripting?.executeScript) return false;
  try {
    await chrome.scripting.insertCSS({
      target: { tabId },
      files: ["content.css"],
    });
    // Inject isolated content script before MAIN hook so message listeners are active
    // before PerformanceObserver(buffered: true) replays observed media URLs.
    await chrome.scripting.executeScript({
      target: { tabId },
      files: ["content.js"],
      world: "ISOLATED",
    });
    await chrome.scripting.executeScript({
      target: { tabId },
      files: ["injected.js"],
      world: "MAIN",
    });
    return true;
  } catch {
    return false;
  }
}

async function handleSyncSiteScripts(req: SyncSiteScriptsRequest): Promise<SyncSiteScriptsResponse> {
  try {
    const settings = await loadSettings();
    await syncCustomSiteScripts(settings.enabledSites);

    const injectedTabIds: number[] = [];
    const targetHost = normalizeHostname(req.injectHostname);
    if (targetHost && isSiteEnabled(targetHost, settings.enabledSites)) {
      const candidateTabs = await chrome.tabs.query({}).catch(() => [] as chrome.tabs.Tab[]);
      const matchingTabIds: number[] = [];
      for (const tab of candidateTabs) {
        if (typeof tab.id !== "number") continue;
        const tabHost = extractSupportedHostname(tab.url);
        if (tabHost === targetHost) {
          matchingTabIds.push(tab.id);
        }
      }
      if (
        typeof req.activeTabId === "number" &&
        !matchingTabIds.includes(req.activeTabId)
      ) {
        const activeTab = await chrome.tabs.get(req.activeTabId).catch(() => null);
        const activeHost = extractSupportedHostname(activeTab?.url);
        if (!activeHost || activeHost === targetHost) {
          matchingTabIds.unshift(req.activeTabId);
        }
      } else if (typeof req.activeTabId === "number") {
        const idx = matchingTabIds.indexOf(req.activeTabId);
        if (idx > 0) {
          matchingTabIds.splice(idx, 1);
          matchingTabIds.unshift(req.activeTabId);
        }
      }

      for (const tabId of matchingTabIds) {
        const alreadyRunning = await tabRespondsToSettings(tabId, settings);
        if (!alreadyRunning) {
          const injected = await injectScriptsIntoTab(tabId);
          if (injected) injectedTabIds.push(tabId);
        }
      }
    }

    return { ok: true, injectedTabIds };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

chrome.runtime.onInstalled.addListener(() => {
  void syncCustomSiteScripts();
});

chrome.runtime.onStartup.addListener(() => {
  void syncCustomSiteScripts();
});

chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName === "sync" && SETTINGS_KEY in changes) {
    void syncCustomSiteScripts();
    const { oldValue, newValue } = changes[SETTINGS_KEY];
    const oldSettings = oldValue as Partial<ExtensionSettings> | undefined;
    const newSettings = newValue as Partial<ExtensionSettings> | undefined;
    const wasEnabled = oldSettings?.pauseOnBattery === true;
    const isEnabled = newSettings?.pauseOnBattery === true;
    if (wasEnabled !== isEnabled) {
      void syncBatteryPauseSetting();
    }
    const prevLowPower = oldSettings?.webgpuLowPower === true;
    const nextLowPower = newSettings?.webgpuLowPower === true;
    if (prevLowPower !== nextLowPower) {
      void recycleOffscreenForPowerPreference();
    }
  }
});

if (chrome.permissions?.onAdded) {
  chrome.permissions.onAdded.addListener((perms) => {
    const addedHosts = extractCustomHostsFromOrigins(perms.origins);
    if (addedHosts.length === 0) return;
    void (async () => {
      let settings = await loadSettings();
      let nextSites = settings.enabledSites;
      for (const host of addedHosts) {
        nextSites = addEnabledSite(nextSites, host);
      }
      if (!sameStringList(nextSites, settings.enabledSites)) {
        settings = await saveSettings({ enabledSites: nextSites });
      }
      for (const host of addedHosts) {
        await handleSyncSiteScripts({
          type: "SYNC_SITE_SCRIPTS",
          injectHostname: host,
        });
      }
    })();
  });
}

if (chrome.permissions?.onRemoved) {
  chrome.permissions.onRemoved.addListener(() => {
    void syncCustomSiteScripts();
  });
}

void syncCustomSiteScripts();

function enqueueStatsUpdate(
  updater: (prev: LocalUsageStats) => LocalUsageStats
): Promise<LocalUsageStats> {
  const next = statsQueue.then(async () => {
    const prev = await loadUsageStats();
    const updated = updater(prev);
    await saveUsageStats(updated);
    return updated;
  });
  statsQueue = next.catch(() => undefined);
  return next;
}

function enqueueCacheOp<T>(fn: () => Promise<T>): Promise<T> {
  const next = cacheQueue.then(fn);
  cacheQueue = next.catch(() => undefined);
  return next;
}


let batteryPauseSync: Promise<void> | null = null;
let batteryPauseBroadcast = Promise.resolve();
let batteryPaused: boolean | undefined;
let batteryWork = new AbortController();

function setBatteryPaused(paused: boolean): void {
  if (paused === batteryPaused) return;
  batteryPaused = paused;
  if (paused) {
    batteryWork.abort(new Error(BATTERY_PAUSE_MESSAGE));
  } else {
    batteryWork = new AbortController();
  }

  // Preserve transition order across tabs, including a quick unplug and reconnect.
  batteryPauseBroadcast = batteryPauseBroadcast.then(async () => {
    const tabs = await chrome.tabs.query({});
    for (const { id } of tabs) {
      if (id !== undefined) {
        void chrome.tabs.sendMessage(id, { type: "BATTERY_PAUSE_CHANGED", paused })
          .catch(() => undefined);
      }
    }
  }).catch(() => undefined);
}

function syncBatteryPauseSetting(): Promise<void> {
  // Serialize setting changes so a delayed battery read cannot re-enable an old preference.
  const next = (batteryPauseSync ?? Promise.resolve()).then(async () => {
    const { pauseOnBattery } = await loadSettings();
    if (pauseOnBattery || await hasOffscreenDocument()) {
      const response = await forwardToOffscreen<{ ok: boolean }>({
        type: "SET_BATTERY_PAUSE",
        enabled: pauseOnBattery,
      });
      if (!response?.ok) throw new Error("Unable to read battery power state");
    } else {
      setBatteryPaused(false);
    }
  }).catch(() => {
    if (batteryPauseSync === next) {
      batteryPauseSync = null;
      setBatteryPaused(false);
    }
  });
  batteryPauseSync = next;
  return next;
}

async function getBatteryPauseState(): Promise<BatteryPauseState> {
  await (batteryPauseSync ?? syncBatteryPauseSetting());
  return { paused: batteryPaused === true };
}

let cachedBuiltinVersion: string | null = null;

async function getBuiltinHeadVersion(): Promise<string> {
  if (cachedBuiltinVersion) return cachedBuiltinVersion;
  try {
    const resp = await fetch(chrome.runtime.getURL("models/sponsor_head_meta.json"));
    if (resp.ok) {
      const meta = (await resp.json()) as {
        arch?: string;
        trained_at?: string;
        encoder_quantization?: string;
      };
      const arch = meta?.arch ?? "v2";
      const trainedAt = meta?.trained_at ?? "unknown";
      const encQuant = meta?.encoder_quantization ?? "default";
      cachedBuiltinVersion = `builtin:${arch}:${trainedAt}:${encQuant}`;
      return cachedBuiltinVersion;
    }
  } catch {
    // Optional metadata file
  }
  cachedBuiltinVersion = "builtin:v2";
  return cachedBuiltinVersion;
}

async function getCurrentHeadInfo(): Promise<CustomHeadInfo> {
  try {
    const stored = await loadCustomSponsorHead();
    if (stored?.info?.isCustom) {
      return stored.info;
    }
  } catch {
    // Fall back to builtin head metadata
  }
  return {
    isCustom: false,
    name: "Built-in SponsorSkipperNet v1.2",
    sizeBytes: 0,
    updatedAt: 0,
  };
}

async function getCurrentHeadVersion(): Promise<string> {
  const info = await getCurrentHeadInfo();
  if (info.isCustom) {
    return `custom:${info.name}:${info.updatedAt}`;
  }
  return getBuiltinHeadVersion();
}

function isSegmentCoveredByRanges(seg: SponsorSegment, ranges: TimeRange[]): boolean {
  const mid = (seg.start + seg.end) / 2;
  for (const r of ranges) {
    if (mid >= r.start - 0.5 && mid <= r.end + 0.5) {
      return true;
    }
  }
  return false;
}

function updateActionBadge(tabId: number, status: AnalysisStatus): void {
  try {
    if (status.phase === "error") {
      void chrome.action.setBadgeText({ tabId, text: "!" }).catch(() => undefined);
      void chrome.action.setBadgeBackgroundColor({ tabId, color: "#ef4444" }).catch(() => undefined);
      return;
    }
    if (status.phase === "disabled" || status.phase === "paused_on_battery") {
      void chrome.action.setBadgeText({ tabId, text: "" }).catch(() => undefined);
      return;
    }
    const count = Array.isArray(status.segments) ? status.segments.length : 0;
    if (count > 0) {
      void chrome.action.setBadgeText({ tabId, text: String(count) }).catch(() => undefined);
      void chrome.action.setBadgeBackgroundColor({ tabId, color: "#00a205" }).catch(() => undefined);
      return;
    }
    void chrome.action.setBadgeText({ tabId, text: "" }).catch(() => undefined);
  } catch {
    // Ignore closed tabs
  }
}

async function handlePrefetchMedia(req: PrefetchMediaRequest): Promise<PrefetchMediaResponse> {
  await getBatteryPauseState();
  const batterySignal = batteryWork.signal;
  const controller = new AbortController();
  const abortForBattery = () => controller.abort(batterySignal.reason);
  try {
    batterySignal.throwIfAborted();
    batterySignal.addEventListener("abort", abortForBattery, { once: true });
    const urlObj = new URL(req.url);
    if (urlObj.protocol !== "http:" && urlObj.protocol !== "https:") {
      return { ok: false, status: 0, error: "Unsupported protocol for prefetch" };
    }

    const headers: Record<string, string> = {};
    if (req.rangeHeader) {
      headers["Range"] = req.rangeHeader;
    }

    const timer = setTimeout(() => controller.abort(), 15_000);
    let resp: Response;
    try {
      resp = await fetch(urlObj.href, {
        method: "GET",
        headers,
        credentials: "omit",
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timer);
    }

    const contentType = resp.headers.get("content-type") ?? "";
    const contentRange = resp.headers.get("content-range") ?? "";
    const contentLengthRaw = resp.headers.get("content-length") ?? "";
    const contentLength = contentLengthRaw ? Number.parseInt(contentLengthRaw, 10) : 0;

    if (!resp.ok) {
      return {
        ok: false,
        status: resp.status,
        contentType,
        contentRange,
        contentLength,
        error: `HTTP ${resp.status}`,
      };
    }

    const maxBytes = req.maxBytes ?? DEFAULT_PREFETCH_MAX_BYTES;
    if (contentLength > maxBytes) {
      return {
        ok: false,
        status: resp.status,
        contentType,
        contentRange,
        contentLength,
        error: `Response exceeds prefetch cap (${contentLength} > ${maxBytes})`,
      };
    }

    const buf = await resp.arrayBuffer();
    batterySignal.throwIfAborted();
    if (buf.byteLength === 0 || buf.byteLength > maxBytes) {
      return {
        ok: false,
        status: resp.status,
        contentType,
        contentRange,
        contentLength: buf.byteLength,
        error: buf.byteLength === 0 ? "Empty response" : "Response exceeded maxBytes",
      };
    }

    return {
      ok: true,
      status: resp.status,
      contentType,
      contentRange,
      contentLength: buf.byteLength,
      dataBase64: uint8ArrayToBase64(new Uint8Array(buf)),
    };
  } catch (err) {
    return {
      ok: false,
      status: 0,
      error: err instanceof Error ? err.message : String(err),
    };
  } finally {
    batterySignal.removeEventListener("abort", abortForBattery);
  }
}

async function handleEncodeAudioBatch(
  req: EncodeAudioBatchRequest
): Promise<EncodeAudioBatchResponse> {
  try {
    await getBatteryPauseState();
    batteryWork.signal.throwIfAborted();
    const resp = await forwardToOffscreen<EncodeAudioBatchResponse>(req);
    return resp ?? { ok: false, error: "Local audio encoder returned empty response" };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

async function handlePredictSponsorHead(
  req: PredictSponsorHeadRequest
): Promise<PredictSponsorHeadResponse> {
  try {
    await getBatteryPauseState();
    batteryWork.signal.throwIfAborted();
    const resp = await forwardToOffscreen<PredictSponsorHeadResponse>(req);
    return resp ?? { ok: false, error: "Local SponsorSkipperNet head returned empty response" };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

async function handleGetModelInfo(req: GetModelInfoRequest): Promise<GetModelInfoResponse> {
  try {
    const resp = await forwardToOffscreen<GetModelInfoResponse>(req);
    if (resp) return resp;
  } catch (err) {
    const fallbackHead = await getCurrentHeadInfo();
    return {
      ok: false,
      activeBackend: "unknown",
      encoderLoaded: false,
      headLoaded: false,
      headInfo: fallbackHead,
      error: err instanceof Error ? err.message : String(err),
    };
  }

  return {
    ok: false,
    activeBackend: "unknown",
    encoderLoaded: false,
    headLoaded: false,
    headInfo: await getCurrentHeadInfo(),
    error: "Unable to read local model state",
  };
}

async function handleReloadSponsorHead(
  req: ReloadSponsorHeadRequest
): Promise<ReloadSponsorHeadResponse> {
  try {
    const resp = await forwardToOffscreen<ReloadSponsorHeadResponse>(req);
    if (!resp) return { ok: false, error: "No response while reloading head" };
    if (resp.ok) {
      await enqueueCacheOp(() => clearSegmentCache());
    }
    return resp;
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

async function handleSaveLocalScanResult(
  req: SaveLocalScanResultRequest
): Promise<SaveLocalScanResultResponse> {
  const settings = await loadSettings();
  const headVersion = await getCurrentHeadVersion();
  const mediaKey = req.media.mediaKey;
  const clampDur =
    typeof req.media.duration === "number" &&
    Number.isFinite(req.media.duration) &&
    req.media.duration > 0
      ? req.media.duration
      : Infinity;
  const addedElapsedMs = Math.max(0, Math.round(req.addedElapsedMs || 0));
  const addedAudioSec = Math.max(
    0,
    Number.isFinite(req.addedAudioSec) ? req.addedAudioSec : 0
  );

  const merged = await enqueueCacheOp(async () => {
    const rawPrev = await getCachedResult(mediaKey, settings.cacheTtlHours);
    const prev = rawPrev && rawPrev.headVersion === headVersion ? rawPrev : null;

    const incomingRanges = mergeTimeRanges(req.scannedRanges ?? [], clampDur);
    const nextRanges = mergeTimeRanges(
      [...(prev?.scannedRanges ?? []), ...incomingRanges],
      clampDur
    );

    const preservedPrevSegments = (prev?.segments ?? []).filter(
      (seg) => !isSegmentCoveredByRanges(seg, incomingRanges)
    );
    const nextSegments = mergeDiscoveredSegments(preservedPrevSegments, req.segments ?? []);

    const prevSegCount = prev?.segments.length ?? 0;
    const segDelta = nextSegments.length - prevSegCount;
    const videoElapsedMs = (prev?.videoElapsedMs ?? 0) + addedElapsedMs;

    await setCachedResult({
      mediaKey,
      hostname: req.media.hostname,
      title: req.media.title,
      headVersion,
      segments: nextSegments,
      scannedRanges: nextRanges,
      duration: req.media.duration,
      videoElapsedMs,
      createdAt: Date.now(),
    });

    return {
      segments: nextSegments,
      scannedRanges: nextRanges,
      videoElapsedMs,
      segDelta,
    };
  });

  if (
    req.isFirstScanForVideo ||
    addedAudioSec > 0 ||
    addedElapsedMs > 0 ||
    merged.segDelta !== 0
  ) {
    await enqueueStatsUpdate((prevStats) => ({
      ...prevStats,
      totalVideosScanned: prevStats.totalVideosScanned + (req.isFirstScanForVideo ? 1 : 0),
      totalAudioSecScanned: Number(
        (prevStats.totalAudioSecScanned + addedAudioSec).toFixed(2)
      ),
      totalElapsedMs: prevStats.totalElapsedMs + addedElapsedMs,
      totalSegmentsFound: Math.max(0, prevStats.totalSegmentsFound + merged.segDelta),
    }));
  }

  return {
    ok: true,
    segments: merged.segments,
    scannedRanges: merged.scannedRanges,
    videoElapsedMs: merged.videoElapsedMs,
  };
}

async function handleGetCachedSegments(
  req: GetCachedSegmentsRequest
): Promise<GetCachedSegmentsResponse> {
  const settings = await loadSettings();
  const headVersion = await getCurrentHeadVersion();
  const cached = await getCachedResult(req.mediaKey, settings.cacheTtlHours);

  if (!cached) return { ok: false };
  if (cached.headVersion !== headVersion) {
    await enqueueCacheOp(() => removeCachedResult(req.mediaKey));
    return { ok: false };
  }

  return {
    ok: true,
    segments: cached.segments,
    scannedRanges: cached.scannedRanges,
    videoElapsedMs: cached.videoElapsedMs,
  };
}

chrome.runtime.onMessage.addListener((message: RuntimeRequest, sender, sendResponse) => {
  if (!message || typeof message !== "object" || !("type" in message)) {
    return false;
  }

  if ("target" in message && message.target === "offscreen") {
    return false;
  }

  switch (message.type) {
    case "GET_BATTERY_PAUSE":
      void getBatteryPauseState().then(sendResponse);
      return true;

    case "BATTERY_PAUSE_CHANGED":
      if (isOffscreenHostUrl(sender.url ?? "")) {
        setBatteryPaused(message.paused);
        sendResponse({ ok: true });
      }
      return false;

    case "ENCODE_AUDIO_BATCH":
      void handleEncodeAudioBatch(message).then(sendResponse);
      return true;

    case "PREDICT_SPONSOR_HEAD":
      void handlePredictSponsorHead(message).then(sendResponse);
      return true;

    case "PREFETCH_MEDIA":
      void handlePrefetchMedia(message).then(sendResponse);
      return true;

    case "CLEAR_OFFSCREEN_VIDEO_CACHE": {
      const req = message as ClearOffscreenVideoCacheRequest;
      void (async () => {
        if (await hasOffscreenDocument()) {
          await forwardToOffscreen<{ ok: boolean }>(req).catch(() => ({ ok: true }));
        }
        sendResponse({ ok: true });
      })();
      return true;
    }

    case "GET_MODEL_INFO":
      void handleGetModelInfo(message).then(sendResponse);
      return true;

    case "RELOAD_SPONSOR_HEAD":
      void handleReloadSponsorHead(message).then(sendResponse);
      return true;

    case "SAVE_LOCAL_SCAN_RESULT":
      void handleSaveLocalScanResult(message).then(sendResponse);
      return true;

    case "GET_CACHED_SEGMENTS":
      void handleGetCachedSegments(message).then(sendResponse);
      return true;

    case "CLEAR_VIDEO_CACHE": {
      const req = message as ClearVideoCacheRequest;
      void enqueueCacheOp(() => removeCachedResult(req.mediaKey)).then(() =>
        sendResponse({ ok: true })
      );
      return true;
    }

    case "CLEAR_CACHE":
      void enqueueCacheOp(() => clearSegmentCache()).then(() => sendResponse({ ok: true }));
      return true;

    case "GET_USAGE_STATS":
      void loadUsageStats().then((stats) => {
        const resp: GetUsageStatsResponse = { ok: true, stats };
        sendResponse(resp);
      });
      return true;

    case "RESET_USAGE_STATS":
      void statsQueue
        .then(() => resetUsageStats())
        .catch(() => createEmptyLocalStats())
        .then((stats) => {
          const resp: GetUsageStatsResponse = { ok: true, stats };
          sendResponse(resp);
        });
      return true;

    case "RECORD_SKIPPED_TIME": {
      const req = message as RecordSkippedTimeRequest;
      const secs = Number.isFinite(req.seconds) && req.seconds > 0 ? req.seconds : 0;
      if (secs <= 0) {
        sendResponse({ ok: true });
        return false;
      }
      void enqueueStatsUpdate((prev) => ({
        ...prev,
        totalTimeSavedSec: Number((prev.totalTimeSavedSec + secs).toFixed(2)),
      })).then(() => sendResponse({ ok: true }));
      return true;
    }

    case "REPORT_STATUS": {
      const tabId = sender.tab?.id;
      if (typeof tabId === "number") {
        const status = (message as ReportStatusRequest).status;
        tabStatusMap.set(tabId, status);
        updateActionBadge(tabId, status);
      }
      sendResponse({ ok: true });
      return false;
    }

    case "GET_TAB_STATUS": {
      const req = message as GetTabStatusRequest;
      const status = tabStatusMap.get(req.tabId);
      if (!status) void getBatteryPauseState();
      const resp: GetTabStatusResponse = status ? { ok: true, status } : { ok: false };
      sendResponse(resp);
      return false;
    }

    case "SYNC_SITE_SCRIPTS":
      void handleSyncSiteScripts(message).then(sendResponse);
      return true;

    default:
      return false;
  }
});