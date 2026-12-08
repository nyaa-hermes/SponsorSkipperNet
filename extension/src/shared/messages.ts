import type {
  ActiveInferenceBackend,
  AnalysisStatus,
  CustomHeadInfo,
  ExtensionSettings,
  InferenceBackendPreference,
  InferencePacingHint,
  LocalUsageStats,
  MediaIdentity,
  SponsorSegment,
  TimeRange,
} from "./types";

/**
 * Wire name for the MAIN-world hook's `window.postMessage` channel. It is the
 * extension's last page-observable trace on purpose: a page listening for
 * `message` events can infer that SponsorSkipperNet runs here (nothing more —
 * neither detections nor settings cross this channel). `injected.js` and
 * `content.js` must agree on it, so renaming is a deliberate protocol break,
 * not a per-release edit.
 */
export const MEDIA_HOOK_CHANNEL = "SPONSOR_SKIPPER_NET_MEDIA_HOOK_V1";
export const BATTERY_PAUSE_MESSAGE = "Paused on battery power";

export interface BatteryPauseState {
  paused: boolean;
}

export interface BatteryPauseChanged extends BatteryPauseState {
  type: "BATTERY_PAUSE_CHANGED";
}

export interface SetBatteryPauseRequest {
  type: "SET_BATTERY_PAUSE";
  target?: "offscreen";
  enabled: boolean;
}

// --- Content -> Background -> Offscreen Inference Messages ---

export interface EncodeAudioBatchRequest {
  type: "ENCODE_AUDIO_BATCH";
  target?: "offscreen";
  mediaKey: string;
  /** Base64 encoded audio container (fMP4, MP3, WebM, OGG, WAV) decoded via OfflineAudioContext. */
  audioBase64?: string;
  /** Base64 encoded raw mono Float32 PCM at `pcmSampleRate` Hz (for live AudioContext capture). */
  pcmFloat32Base64?: string;
  pcmSampleRate?: number;
  /** Actual decoded start timestamp (seconds, includes left overlap fragment if any). */
  decodeStartSec: number;
  /** Inclusive start of non-overlapping core region to retain in offscreen 4Hz cache. */
  keepStartSec: number;
  /** Exclusive end of core region (null = through end of decoded batch). */
  keepEndSec: number | null;
  totalDuration: number;
  backendPreference: InferenceBackendPreference;
  pacing?: InferencePacingHint;
}

export interface EncodeAudioBatchResponse {
  ok: boolean;
  /** Exact core region stored in offscreen 4Hz cache (seconds). */
  filledStartSec?: number;
  filledEndSec?: number;
  actualDurationSec?: number;
  activeBackend?: ActiveInferenceBackend;
  elapsedMs?: number;
  error?: string;
}

export interface PredictSponsorHeadRequest {
  type: "PREDICT_SPONSOR_HEAD";
  target?: "offscreen";
  mediaKey: string;
  islandStartSec: number;
  islandEndSec: number;
  totalDuration: number;
  sponsorThreshold: number;
  otherThreshold: number;
  backendPreference: InferenceBackendPreference;
  pacing?: InferencePacingHint;
}

export interface PredictSponsorHeadResponse {
  ok: boolean;
  segments?: SponsorSegment[];
  activeBackend?: ActiveInferenceBackend;
  headArch?: "v1" | "v2";
  elapsedMs?: number;
  error?: string;
}

export interface ClearOffscreenVideoCacheRequest {
  type: "CLEAR_OFFSCREEN_VIDEO_CACHE";
  target?: "offscreen";
  mediaKey?: string;
}

export interface GetModelInfoRequest {
  type: "GET_MODEL_INFO";
  target?: "offscreen";
}

export interface GetModelInfoResponse {
  ok: boolean;
  activeBackend: ActiveInferenceBackend;
  encoderLoaded: boolean;
  headLoaded: boolean;
  headInfo: CustomHeadInfo;
  error?: string;
}

export interface ReloadSponsorHeadRequest {
  type: "RELOAD_SPONSOR_HEAD";
  target?: "offscreen";
}

export interface ReloadSponsorHeadResponse {
  ok: boolean;
  headInfo?: CustomHeadInfo;
  error?: string;
}

// --- Generic Background Fetch Helper for Speculative Prefetching ---

export interface PrefetchMediaRequest {
  type: "PREFETCH_MEDIA";
  url: string;
  rangeHeader?: string;
  maxBytes?: number;
}

export interface PrefetchMediaResponse {
  ok: boolean;
  status: number;
  contentType?: string;
  contentRange?: string;
  contentLength?: number;
  dataBase64?: string;
  error?: string;
}

// --- Cache, Status & Stats Messages ---

export interface SaveLocalScanResultRequest {
  type: "SAVE_LOCAL_SCAN_RESULT";
  media: MediaIdentity;
  segments: SponsorSegment[];
  scannedRanges: TimeRange[];
  addedElapsedMs: number;
  addedAudioSec: number;
  isFirstScanForVideo: boolean;
}

export interface SaveLocalScanResultResponse {
  ok: boolean;
  segments: SponsorSegment[];
  scannedRanges: TimeRange[];
  videoElapsedMs: number;
}

export interface GetCachedSegmentsRequest {
  type: "GET_CACHED_SEGMENTS";
  mediaKey: string;
}

export interface GetCachedSegmentsResponse {
  ok: boolean;
  segments?: SponsorSegment[];
  scannedRanges?: TimeRange[];
  videoElapsedMs?: number;
}

export interface ClearVideoCacheRequest {
  type: "CLEAR_VIDEO_CACHE";
  mediaKey: string;
}

export interface ReportStatusRequest {
  type: "REPORT_STATUS";
  status: AnalysisStatus;
}

export interface GetTabStatusRequest {
  type: "GET_TAB_STATUS";
  tabId: number;
}

export interface GetTabStatusResponse {
  ok: boolean;
  status?: AnalysisStatus;
}

export interface GetUsageStatsRequest {
  type: "GET_USAGE_STATS";
}

export interface GetUsageStatsResponse {
  ok: boolean;
  stats: LocalUsageStats;
}

export interface ResetUsageStatsRequest {
  type: "RESET_USAGE_STATS";
}

export interface RecordSkippedTimeRequest {
  type: "RECORD_SKIPPED_TIME";
  seconds: number;
}

export interface TriggerContentActionRequest {
  type: "TRIGGER_REANALYZE" | "SEEK_TO_TIME" | "SETTINGS_UPDATED";
  forceRefresh?: boolean;
  time?: number;
  settings?: ExtensionSettings;
}

export interface ClearCacheRequest {
  type: "CLEAR_CACHE";
}

export interface SyncSiteScriptsRequest {
  type: "SYNC_SITE_SCRIPTS";
  /** Optional hostname that was just enabled so open tabs can be injected immediately. */
  injectHostname?: string;
  /** Optional active tab ID to prioritize during immediate injection. */
  activeTabId?: number;
}

export interface SyncSiteScriptsResponse {
  ok: boolean;
  injectedTabIds?: number[];
  error?: string;
}

export type RuntimeRequest =
  | { type: "GET_BATTERY_PAUSE" }
  | BatteryPauseChanged
  | SetBatteryPauseRequest
  | EncodeAudioBatchRequest
  | PredictSponsorHeadRequest
  | ClearOffscreenVideoCacheRequest
  | GetModelInfoRequest
  | ReloadSponsorHeadRequest
  | PrefetchMediaRequest
  | SaveLocalScanResultRequest
  | GetCachedSegmentsRequest
  | ClearVideoCacheRequest
  | ReportStatusRequest
  | GetTabStatusRequest
  | GetUsageStatsRequest
  | ResetUsageStatsRequest
  | RecordSkippedTimeRequest
  | TriggerContentActionRequest
  | ClearCacheRequest
  | SyncSiteScriptsRequest;
