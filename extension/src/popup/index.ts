import {
  formatAudioDuration,
  formatElapsedDuration,
  formatTimeMMSS,
} from "../core/format";
import { getTotalScannedSeconds, mergeTimeRanges } from "../core/scan-window";
import { CATEGORY_LIST, CATEGORY_MAP, DEFAULT_SETTINGS } from "../shared/categories";
import { BATTERY_PAUSE_MESSAGE } from "../shared/messages";
import type {
  GetModelInfoResponse,
  GetTabStatusResponse,
  GetUsageStatsResponse,
  ReloadSponsorHeadResponse,
  SyncSiteScriptsResponse,
  TriggerContentActionRequest,
} from "../shared/messages";
import {
  addEnabledSite,
  buildMatchPatternsForHostnames,
  buildPermissionOrigins,
  DEFAULT_ENABLED_ROOT_DOMAINS,
  extractSupportedHostname,
  isDefaultEnabledSite,
  isSiteEnabled,
  removeEnabledSite,
} from "../shared/site-access";
import {
  DEFAULT_SITE_POLICY,
  parseSitePolicy,
  readSitePolicyGlobalInPage,
  SITE_POLICY_GLOBAL_KEY,
  type SitePolicy,
} from "../shared/site-policy";
import {
  clearCustomSponsorHead,
  createEmptyLocalStats,
  loadSettings,
  saveCustomSponsorHead,
  saveSettings,
} from "../shared/storage";
import type {
  AnalysisPhase,
  AnalysisStatus,
  AudioAcquisitionMode,
  ComputeThrottleMode,
  CustomHeadInfo,
  ExtensionSettings,
  InferenceBackendPreference,
  LocalUsageStats,
  NoticeVisibilityMode,
  SegmentCategory,
  SkipAction,
  SponsorSegment,
} from "../shared/types";

const ACTION_OPTIONS: ReadonlyArray<{ value: SkipAction; label: string }> = [
  { value: "auto", label: "Auto Skip" },
  { value: "manual", label: "Manual Prompt" },
  { value: "overlay", label: "Overlay Only" },
  { value: "disabled", label: "Disabled" },
];

const ACTION_SHORT_LABELS: Record<SkipAction, string> = {
  auto: "Auto Skip",
  manual: "Manual",
  overlay: "Overlay",
  disabled: "Off",
};

const MODE_LABELS: Record<AudioAcquisitionMode, string> = {
  prefetch: "Prefetch",
  mse: "MSE Tap",
  direct: "Direct Stream",
  live: "Live Tap",
  cache: "Cache",
  idle: "",
};

const LOADING_PHASES = new Set<AnalysisPhase>([
  "detecting_media",
  "loading_model",
  "fetching_audio",
  "scanning_local",
  "listening_live",
]);

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing DOM element: #${id}`);
  return el as T;
}

async function sendRuntimeMessage<T>(payload: unknown): Promise<T | null> {
  try {
    const response = await chrome.runtime.sendMessage(payload);
    return (response ?? null) as T | null;
  } catch {
    return null;
  }
}

async function getActiveTab(): Promise<chrome.tabs.Tab | null> {
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  return tabs[0] ?? null;
}

async function probeActiveTabSitePolicy(tabId: number | null): Promise<SitePolicy> {
  if (tabId === null || !chrome.scripting?.executeScript) {
    return DEFAULT_SITE_POLICY;
  }
  try {
    const results = await chrome.scripting.executeScript({
      target: { tabId },
      world: "MAIN",
      func: readSitePolicyGlobalInPage,
      args: [SITE_POLICY_GLOBAL_KEY],
    });
    return parseSitePolicy(results?.[0]?.result);
  } catch {
    return DEFAULT_SITE_POLICY;
  }
}

async function sendToTab(
  tabId: number | null,
  payload: TriggerContentActionRequest
): Promise<boolean> {
  if (tabId === null) return false;
  try {
    await chrome.tabs.sendMessage(tabId, payload);
    return true;
  } catch {
    return false;
  }
}

async function broadcastSettingsToTabs(
  activeTabId: number | null,
  settings: ExtensionSettings
): Promise<void> {
  const payload: TriggerContentActionRequest = { type: "SETTINGS_UPDATED", settings };
  const notified = new Set<number>();
  if (activeTabId !== null) {
    notified.add(activeTabId);
    await sendToTab(activeTabId, payload);
  }
  try {
    const tabs = await chrome.tabs.query({ currentWindow: true });
    for (const tab of tabs) {
      if (typeof tab.id === "number" && !notified.has(tab.id)) {
        notified.add(tab.id);
        void sendToTab(tab.id, payload);
      }
    }
  } catch {
    // Ignore restricted tabs
  }
}

function formatSizeMb(sizeBytes: number): string {
  if (!Number.isFinite(sizeBytes) || sizeBytes <= 0) return "";
  return `${(sizeBytes / (1024 * 1024)).toFixed(1)} MB`;
}

function getPhaseDisplay(phase: AnalysisPhase): {
  label: string;
  tone: "is-loading" | "is-ready" | "is-error" | "";
} {
  switch (phase) {
    case "detecting_media":
      return { label: "Detecting Media", tone: "is-loading" };
    case "loading_model":
      return { label: "Loading Model", tone: "is-loading" };
    case "fetching_audio":
      return { label: "Prefetching Audio", tone: "is-loading" };
    case "scanning_local":
      return { label: "Scanning Locally", tone: "is-loading" };
    case "buffered":
      return { label: "Buffered Ahead", tone: "is-ready" };
    case "listening_live":
      return { label: "Live Capture", tone: "is-loading" };
    case "ready":
      return { label: "Scan Complete", tone: "is-ready" };
    case "disabled":
      return { label: "Paused", tone: "" };
    case "paused_on_battery":
      return { label: BATTERY_PAUSE_MESSAGE, tone: "" };
    case "error":
      return { label: "Error", tone: "is-error" };
    case "idle":
    default:
      return { label: "Idle", tone: "" };
  }
}

function getSegmentKey(seg: SponsorSegment): string {
  return seg.id || `${seg.category}:${seg.start.toFixed(1)}-${seg.end.toFixed(1)}`;
}

async function initPopup(): Promise<void> {
  const masterEnabled = byId<HTMLInputElement>("master-enabled");
  const tabButtons = Array.from(document.querySelectorAll<HTMLButtonElement>(".tab-btn"));
  const tabPanels = Array.from(document.querySelectorAll<HTMLElement>(".tab-panel"));

  const siteDisabledCard = byId<HTMLElement>("site-disabled-card");
  const siteDisabledBadge = byId<HTMLElement>("site-disabled-badge");
  const siteDisabledHost = byId<HTMLElement>("site-disabled-host");
  const siteDisabledDesc = byId<HTMLElement>("site-disabled-desc");
  const siteDisabledReason = byId<HTMLElement>("site-disabled-reason");
  const btnEnableSite = byId<HTMLButtonElement>("btn-enable-site");
  const customSiteBar = byId<HTMLElement>("custom-site-bar");
  const customSiteHost = byId<HTMLElement>("custom-site-host");
  const btnDisableSite = byId<HTMLButtonElement>("btn-disable-site");
  const siteConfirmModal = byId<HTMLElement>("site-confirm-modal");
  const siteConfirmCard = byId<HTMLElement>("site-confirm-card");
  const siteConfirmBadge = byId<HTMLElement>("site-confirm-badge");
  const siteConfirmTitle = byId<HTMLElement>("site-confirm-title");
  const siteConfirmWarnBox = byId<HTMLElement>("site-confirm-warn-box");
  const siteConfirmWarnLead = byId<HTMLElement>("site-confirm-warn-lead");
  const siteConfirmWarnReason = byId<HTMLElement>("site-confirm-warn-reason");
  const siteConfirmBody = byId<HTMLElement>("site-confirm-body");
  const btnConfirmCancel = byId<HTMLButtonElement>("btn-confirm-cancel");
  const btnConfirmEnable = byId<HTMLButtonElement>("btn-confirm-enable");

  const videoEmptyState = byId<HTMLElement>("video-empty-state");
  const videoEmptyDesc = byId<HTMLElement>("video-empty-desc");
  const videoContent = byId<HTMLElement>("video-content");
  const videoTitle = byId<HTMLElement>("video-title");
  const videoIds = byId<HTMLElement>("video-ids");
  const modePill = byId<HTMLElement>("mode-pill");
  const backendPill = byId<HTMLElement>("backend-pill");
  const statusLine = byId<HTMLElement>("status-line");
  const statusBadge = byId<HTMLElement>("status-badge");
  const statusMessage = byId<HTMLElement>("status-message");
  const progressWrap = byId<HTMLElement>("progress-wrap");
  const progressFill = byId<HTMLElement>("progress-fill");
  const progressPct = byId<HTMLElement>("progress-pct");
  const videoMetricsLine = byId<HTMLElement>("video-metrics-line");
  const errorBox = byId<HTMLElement>("error-box");
  const btnReanalyze = byId<HTMLButtonElement>("btn-reanalyze");
  const segmentsCount = byId<HTMLElement>("segments-count");
  const segmentsSaved = byId<HTMLElement>("segments-saved");
  const segmentsList = byId<HTMLElement>("segments-list");
  const segmentsEmpty = byId<HTMLElement>("segments-empty");

  const statsSubtitle = byId<HTMLElement>("stats-subtitle");
  const statScanned = byId<HTMLElement>("stat-scanned");
  const statSegments = byId<HTMLElement>("stat-segments");
  const statSaved = byId<HTMLElement>("stat-saved");

  const selectBackend = byId<HTMLSelectElement>("setting-inference-backend");
  const liveBackendStatus = byId<HTMLElement>("live-backend-status");
  const selectComputeThrottle = byId<HTMLSelectElement>("setting-compute-throttle");
  const computeThrottleHint = byId<HTMLElement>("compute-throttle-hint");
  const customThrottleFields = byId<HTMLElement>("custom-throttle-fields");
  const inputMaxInferenceSpeed = byId<HTMLInputElement>("setting-max-inference-speed");
  const inputMaxDutyCycle = byId<HTMLInputElement>("setting-max-duty-cycle");
  const selectScanLookahead = byId<HTMLSelectElement>("setting-scan-lookahead");
  const inputPauseWhenVideoPaused = byId<HTMLInputElement>("setting-pause-when-video-paused");
  const inputWebgpuLowPower = byId<HTMLInputElement>("setting-webgpu-low-power");
  const inputSponsorThreshold = byId<HTMLInputElement>("setting-sponsor-threshold");
  const sponsorThresholdVal = byId<HTMLElement>("sponsor-threshold-val");
  const thresholdPresets = Array.from(
    document.querySelectorAll<HTMLButtonElement>("#threshold-presets .preset-chip")
  );
  const inputOtherThreshold = byId<HTMLInputElement>("setting-other-threshold");
  const otherThresholdVal = byId<HTMLElement>("other-threshold-val");
  const categoryRulesList = byId<HTMLElement>("category-rules-list");

  const customHeadStatus = byId<HTMLElement>("custom-head-status");
  const btnImportHead = byId<HTMLButtonElement>("btn-import-head");
  const btnResetHead = byId<HTMLButtonElement>("btn-reset-head");
  const inputCustomHead = byId<HTMLInputElement>("input-custom-head");
  const enabledSitesList = byId<HTMLElement>("enabled-sites-list");

  const inputShowSkipNotice = byId<HTMLInputElement>("setting-show-skip-notice");
  const inputAdvanceSkipNotice = byId<HTMLInputElement>("setting-advance-skip-notice");
  const selectNoticeVisibility = byId<HTMLSelectElement>("setting-notice-visibility");
  const inputNoticeBeforeDuration = byId<HTMLInputElement>("setting-notice-before-duration");
  const inputNoticeDuration = byId<HTMLInputElement>("setting-notice-duration");

  const inputEnabled = byId<HTMLInputElement>("setting-enabled");
  const inputPauseOnBattery = byId<HTMLInputElement>("setting-pause-on-battery");
  const inputAutoAnalyze = byId<HTMLInputElement>("setting-auto-analyze");
  const inputSpeculativePrefetch = byId<HTMLInputElement>("setting-speculative-prefetch");
  const inputSkipOnSeek = byId<HTMLInputElement>("setting-skip-on-seek");
  const inputCacheTtl = byId<HTMLInputElement>("setting-cache-ttl");

  const btnSaveSettings = byId<HTMLButtonElement>("btn-save-settings");
  const btnClearCache = byId<HTMLButtonElement>("btn-clear-cache");
  const btnResetStats = byId<HTMLButtonElement>("btn-reset-stats");
  const settingsToast = byId<HTMLElement>("settings-toast");

  let activeTabId: number | null = null;
  let activeHostname: string | null = null;
  let activeSitePolicy: SitePolicy = DEFAULT_SITE_POLICY;
  let pendingEnableHostname: string | null = null;
  let currentSettings: ExtensionSettings = DEFAULT_SETTINGS;
  let lastStatus: AnalysisStatus | null = null;
  let lastMediaKey = "";
  let lastSegmentsRenderKey = "";
  let toastTimer: number | null = null;
  let pollTimer: number | null = null;

  const expandedSegmentIds = new Set<string>();
  const categorySelectMap = new Map<SegmentCategory, HTMLSelectElement>();

  function switchTab(targetId: "tab-video" | "tab-settings"): void {
    for (const btn of tabButtons) {
      const active = btn.dataset.tab === targetId;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    }
    for (const panel of tabPanels) {
      panel.classList.toggle("active", panel.id === targetId);
    }
    if (targetId === "tab-settings") {
      void refreshModelInfo();
    }
  }

  function showToast(message: string, kind: "ok" | "err"): void {
    if (toastTimer !== null) window.clearTimeout(toastTimer);
    settingsToast.textContent = message;
    settingsToast.className = `toast ${kind}`;
    toastTimer = window.setTimeout(() => {
      settingsToast.classList.add("hidden");
      toastTimer = null;
    }, 3400);
  }

  function updateThresholdPresetHighlight(): void {
    const val = Number(inputSponsorThreshold.value);
    for (const chip of thresholdPresets) {
      const target = Number(chip.dataset.threshold);
      chip.classList.toggle("active", Number.isFinite(target) && Math.abs(val - target) < 0.005);
    }
  }

  function buildCategoryRulesUI(): void {
    categoryRulesList.replaceChildren();
    categorySelectMap.clear();

    for (const cat of CATEGORY_LIST) {
      const row = document.createElement("div");
      row.className = "category-rule-row";
      row.title = cat.description;

      const info = document.createElement("div");
      info.className = "category-rule-info";

      const dot = document.createElement("span");
      dot.className = "cat-dot";
      dot.style.backgroundColor = cat.color;

      const name = document.createElement("span");
      name.className = "category-rule-name";
      name.textContent = cat.name;

      info.append(dot, name);

      const select = document.createElement("select");
      select.className = "select category-rule-select";
      select.dataset.category = cat.id;

      for (const opt of ACTION_OPTIONS) {
        const optionEl = document.createElement("option");
        optionEl.value = opt.value;
        optionEl.textContent = opt.label;
        select.appendChild(optionEl);
      }

      categorySelectMap.set(cat.id, select);
      row.append(info, select);
      categoryRulesList.appendChild(row);
    }
  }

  function updateComputeThrottleUI(): void {
    const mode = selectComputeThrottle.value as ComputeThrottleMode;
    customThrottleFields.classList.toggle("hidden", mode !== "custom");
    switch (mode) {
      case "quiet":
        computeThrottleHint.textContent =
          "Paces between 30s chunks (~5× realtime, ≤20% duty) to keep GPU/PSU fans quiet with zero accuracy loss.";
        break;
      case "eco":
        computeThrottleHint.textContent =
          "Uses single-thread CPU WASM (~3× realtime, ≤25% duty) so your discrete GPU stays completely asleep.";
        break;
      case "custom":
        computeThrottleHint.textContent =
          "Set your own speed cap (0 = unlimited) and active compute duty cycle between 30s chunks.";
        break;
      case "full":
      default:
        computeThrottleHint.textContent =
          "No pacing delay; scans the full video as fast as possible.";
        break;
    }
  }

  function populateSettingsForm(settings: ExtensionSettings): void {
    masterEnabled.checked = settings.enabled;
    inputEnabled.checked = settings.enabled;
    selectBackend.value = settings.inferenceBackend;
    selectComputeThrottle.value = settings.computeThrottleMode ?? DEFAULT_SETTINGS.computeThrottleMode;
    inputMaxInferenceSpeed.value = String(
      Math.max(0, Math.min(50, Math.round(settings.maxInferenceSpeed ?? DEFAULT_SETTINGS.maxInferenceSpeed)))
    );
    inputMaxDutyCycle.value = String(
      Math.max(5, Math.min(100, Math.round(settings.maxDutyCyclePct ?? DEFAULT_SETTINGS.maxDutyCyclePct)))
    );
    const lookaheadVal = String(
      Math.max(0, Math.round(settings.scanLookaheadMinutes ?? DEFAULT_SETTINGS.scanLookaheadMinutes))
    );
    selectScanLookahead.value = Array.from(selectScanLookahead.options).some(
      (opt) => opt.value === lookaheadVal
    )
      ? lookaheadVal
      : "0";
    inputPauseWhenVideoPaused.checked = settings.pauseScanWhenVideoPaused === true;
    inputWebgpuLowPower.checked = settings.webgpuLowPower === true;
    updateComputeThrottleUI();

    const sponsorTh = Math.max(0.5, Math.min(0.96, settings.sponsorThreshold));
    inputSponsorThreshold.value = sponsorTh.toFixed(2);
    sponsorThresholdVal.textContent = sponsorTh.toFixed(2);

    const otherTh = Math.max(0.4, Math.min(0.95, settings.otherThreshold));
    inputOtherThreshold.value = otherTh.toFixed(2);
    otherThresholdVal.textContent = otherTh.toFixed(2);

    inputAutoAnalyze.checked = settings.autoAnalyzeOnOpen;
    inputPauseOnBattery.checked = settings.pauseOnBattery;
    inputSpeculativePrefetch.checked = settings.speculativePrefetch;
    inputSkipOnSeek.checked = settings.skipOnSeekToSegment;
    inputShowSkipNotice.checked = settings.showSkipNotice;
    inputAdvanceSkipNotice.checked = settings.advanceSkipNotice;
    selectNoticeVisibility.value = settings.noticeVisibilityMode ?? DEFAULT_SETTINGS.noticeVisibilityMode;
    inputNoticeBeforeDuration.value = String(
      Math.max(1, Math.min(10, Math.round(settings.skipNoticeDurationBeforeSec)))
    );
    inputNoticeDuration.value = String(
      Math.max(1, Math.min(15, Math.round(settings.skipNoticeDurationSec)))
    );
    inputCacheTtl.value = String(Math.max(0, Math.min(720, Math.round(settings.cacheTtlHours))));

    for (const [catId, selectEl] of categorySelectMap.entries()) {
      selectEl.value = settings.categories[catId] ?? DEFAULT_SETTINGS.categories[catId];
    }
    updateThresholdPresetHighlight();
    renderEnabledSitesList(settings.enabledSites);
  }

  function isActiveSiteDisabled(): boolean {
    if (!activeHostname) return false;
    return !isSiteEnabled(activeHostname, currentSettings.enabledSites);
  }

  function isActiveSiteCustomEnabled(): boolean {
    if (!activeHostname) return false;
    return !isDefaultEnabledSite(activeHostname) && isSiteEnabled(activeHostname, currentSettings.enabledSites);
  }

  function openSiteConfirmModal(hostname: string, policy: SitePolicy): void {
    pendingEnableHostname = hostname;
    const isSiteWarn = policy.level === "warn";

    siteConfirmCard.classList.toggle("is-site-warn", isSiteWarn);
    siteConfirmBadge.classList.toggle("is-site-warn", isSiteWarn);

    if (isSiteWarn) {
      siteConfirmBadge.textContent = "⚠ Not Recommended by Site";
      siteConfirmTitle.textContent = "This site does not recommend SponsorSkipperNet";
      siteConfirmWarnLead.textContent = `${hostname} recommends not using SponsorSkipperNet on this page.`;
      if (policy.reason) {
        siteConfirmWarnReason.textContent = policy.reason;
        siteConfirmWarnReason.classList.remove("hidden");
      } else {
        siteConfirmWarnReason.textContent = "";
        siteConfirmWarnReason.classList.add("hidden");
      }
      siteConfirmWarnBox.classList.remove("hidden");
      siteConfirmBody.replaceChildren(
        document.createTextNode(
          "Enabling SponsorSkipperNet here may interfere with playback or site features. Continue only if you still want to enable it."
        )
      );
    } else {
      siteConfirmBadge.textContent = "Untested Website";
      siteConfirmTitle.textContent = "Enable on this website?";
      siteConfirmWarnBox.classList.add("hidden");
      siteConfirmWarnReason.textContent = "";
      siteConfirmWarnReason.classList.add("hidden");

      const hostStrong = document.createElement("strong");
      hostStrong.textContent = hostname;
      siteConfirmBody.replaceChildren(
        document.createTextNode("SponsorSkipperNet has not been tested on "),
        hostStrong,
        document.createTextNode(
          ". While it may work on standard HTML5 players, it could fail to detect segments, misfire, or interfere with playback. Use at your own risk."
        )
      );
    }

    siteConfirmModal.classList.remove("hidden");
    btnConfirmCancel.focus();
  }

  function closeSiteConfirmModal(): void {
    pendingEnableHostname = null;
    siteConfirmModal.classList.add("hidden");
  }

  function renderSiteAccessUI(): void {
    if (!activeHostname) {
      siteDisabledCard.classList.add("hidden");
      customSiteBar.classList.add("hidden");
      videoEmptyDesc.textContent = "Open an enabled site with a video or audio player.";
      return;
    }

    if (isActiveSiteDisabled()) {
      const isBlockedBySite = activeSitePolicy.level === "disable";
      siteDisabledHost.textContent = activeHostname;
      siteDisabledHost.title = activeHostname;
      siteDisabledCard.classList.toggle("is-site-blocked", isBlockedBySite);
      siteDisabledBadge.classList.toggle("is-blocked", isBlockedBySite);

      if (isBlockedBySite) {
        siteDisabledBadge.textContent = "Disabled by site";
        const hostStrong = document.createElement("strong");
        hostStrong.textContent = activeHostname;
        siteDisabledDesc.replaceChildren(
          hostStrong,
          document.createTextNode(" has disabled SponsorSkipperNet on this page.")
        );
        if (activeSitePolicy.reason) {
          siteDisabledReason.textContent = activeSitePolicy.reason;
          siteDisabledReason.classList.remove("hidden");
        } else {
          siteDisabledReason.textContent = "";
          siteDisabledReason.classList.add("hidden");
        }
        btnEnableSite.textContent = "Disabled by site";
        btnEnableSite.disabled = true;
      } else {
        siteDisabledBadge.textContent = "Site disabled";
        siteDisabledDesc.replaceChildren(
          document.createTextNode(
            "SponsorSkipperNet stays off on every site until you enable it here. Enabling asks the browser for access to this site only."
          )
        );
        siteDisabledReason.textContent = "";
        siteDisabledReason.classList.add("hidden");
        btnEnableSite.textContent = `Enable on ${activeHostname}`;
        btnEnableSite.disabled = false;
      }

      siteDisabledCard.classList.remove("hidden");
      customSiteBar.classList.add("hidden");
      videoEmptyState.classList.add("hidden");
      videoContent.classList.add("hidden");
      return;
    }

    siteDisabledCard.classList.add("hidden");
    if (isActiveSiteCustomEnabled()) {
      customSiteHost.textContent = activeHostname;
      customSiteHost.title = activeHostname;
      customSiteBar.classList.remove("hidden");
      videoEmptyDesc.textContent =
        "Waiting for a video or audio player. If media was already loaded, try reloading the page.";
    } else {
      customSiteBar.classList.add("hidden");
      videoEmptyDesc.textContent = "Open any page with a video or audio player.";
    }
  }

  async function disableSite(hostname: string, showSettingsToast = false): Promise<void> {
    const nextSites = removeEnabledSite(currentSettings.enabledSites, hostname);
    currentSettings = await saveSettings({ enabledSites: nextSites });
    await sendRuntimeMessage<SyncSiteScriptsResponse>({ type: "SYNC_SITE_SCRIPTS" });
    const origins = buildMatchPatternsForHostnames([hostname]);
    if (origins.length > 0 && chrome.permissions?.remove) {
      await chrome.permissions.remove({ origins }).catch(() => undefined);
    }
    await broadcastSettingsToTabs(activeTabId, currentSettings);
    renderEnabledSitesList(currentSettings.enabledSites);
    if (activeHostname === hostname) {
      lastStatus = null;
      activeSitePolicy = await probeActiveTabSitePolicy(activeTabId);
    }
    renderSiteAccessUI();
    if (!isActiveSiteDisabled()) {
      renderVideoStatus(lastStatus);
    }
    if (showSettingsToast) {
      showToast(`Disabled on ${hostname}`, "ok");
    }
  }

  async function confirmEnableSite(hostname: string): Promise<void> {
    btnConfirmEnable.disabled = true;
    btnEnableSite.disabled = true;
    try {
      const origins = buildPermissionOrigins(hostname);
      if (origins.length > 0 && chrome.permissions?.request) {
        const granted = await chrome.permissions.request({ origins });
        if (!granted) {
          closeSiteConfirmModal();
          return;
        }
      }
      const nextSites = addEnabledSite(currentSettings.enabledSites, hostname);
      currentSettings = await saveSettings({ enabledSites: nextSites });
      await sendRuntimeMessage<SyncSiteScriptsResponse>({
        type: "SYNC_SITE_SCRIPTS",
        injectHostname: hostname,
        activeTabId: activeTabId ?? undefined,
      });
      await broadcastSettingsToTabs(activeTabId, currentSettings);
      closeSiteConfirmModal();
      renderEnabledSitesList(currentSettings.enabledSites);
      renderSiteAccessUI();
      renderVideoStatus(lastStatus);
      window.setTimeout(() => void refreshActiveTabStatus(), 280);
    } finally {
      btnConfirmEnable.disabled = false;
      btnEnableSite.disabled = false;
    }
  }

  function renderEnabledSitesList(enabledSites: readonly string[]): void {
    enabledSitesList.replaceChildren();

    // Nothing is enabled out of the box; the row only appears if a build ships
    // default-enabled roots (kept generic so a fork can re-enable one).
    for (const root of DEFAULT_ENABLED_ROOT_DOMAINS) {
      const defaultRow = document.createElement("div");
      defaultRow.className = "site-list-row";

      const defaultInfo = document.createElement("div");
      defaultInfo.className = "site-list-info";

      const defaultHost = document.createElement("span");
      defaultHost.className = "site-list-host";
      defaultHost.textContent = root;

      const defaultPill = document.createElement("span");
      defaultPill.className = "default-site-pill";
      defaultPill.textContent = "Default";

      defaultInfo.append(defaultHost, defaultPill);
      defaultRow.append(defaultInfo);
      enabledSitesList.appendChild(defaultRow);
    }

    for (const host of enabledSites) {
      const row = document.createElement("div");
      row.className = "site-list-row";

      const info = document.createElement("div");
      info.className = "site-list-info";

      const hostEl = document.createElement("span");
      hostEl.className = "site-list-host";
      hostEl.textContent = host;
      hostEl.title = host;

      const badge = document.createElement("span");
      badge.className = "untested-pill";
      badge.textContent = "Untested";

      info.append(hostEl, badge);

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "btn btn-surface btn-xs";
      removeBtn.textContent = "Remove";
      removeBtn.addEventListener("click", () => {
        removeBtn.disabled = true;
        void disableSite(host, true);
      });

      row.append(info, removeBtn);
      enabledSitesList.appendChild(row);
    }
  }

  function readSettingsForm(): Partial<ExtensionSettings> {
    const sponsorThreshold = Math.max(
      0.5,
      Math.min(0.96, Number(inputSponsorThreshold.value) || DEFAULT_SETTINGS.sponsorThreshold)
    );
    const otherThreshold = Math.max(
      0.4,
      Math.min(0.95, Number(inputOtherThreshold.value) || DEFAULT_SETTINGS.otherThreshold)
    );
    const skipNoticeDurationBeforeSec = Math.max(
      1,
      Math.min(
        10,
        Math.round(
          Number(inputNoticeBeforeDuration.value) || DEFAULT_SETTINGS.skipNoticeDurationBeforeSec
        )
      )
    );
    const skipNoticeDurationSec = Math.max(
      1,
      Math.min(15, Math.round(Number(inputNoticeDuration.value) || DEFAULT_SETTINGS.skipNoticeDurationSec))
    );
    const rawTtl = inputCacheTtl.value.trim();
    const parsedTtl = rawTtl === "" ? DEFAULT_SETTINGS.cacheTtlHours : Number(rawTtl);
    const cacheTtlHours = Number.isFinite(parsedTtl)
      ? Math.max(0, Math.min(720, Math.round(parsedTtl)))
      : DEFAULT_SETTINGS.cacheTtlHours;

    const categories = { ...currentSettings.categories };
    for (const [catId, selectEl] of categorySelectMap.entries()) {
      categories[catId] = selectEl.value as SkipAction;
    }

    const rawSpeed = inputMaxInferenceSpeed.value.trim();
    const parsedSpeed = rawSpeed === "" ? DEFAULT_SETTINGS.maxInferenceSpeed : Number(rawSpeed);
    const maxInferenceSpeed = Number.isFinite(parsedSpeed)
      ? Math.max(0, Math.min(50, Math.round(parsedSpeed)))
      : DEFAULT_SETTINGS.maxInferenceSpeed;

    const rawDuty = inputMaxDutyCycle.value.trim();
    const parsedDuty = rawDuty === "" ? DEFAULT_SETTINGS.maxDutyCyclePct : Number(rawDuty);
    const maxDutyCyclePct = Number.isFinite(parsedDuty)
      ? Math.max(5, Math.min(100, Math.round(parsedDuty)))
      : DEFAULT_SETTINGS.maxDutyCyclePct;

    const parsedLookahead = Number(selectScanLookahead.value);
    const scanLookaheadMinutes =
      Number.isFinite(parsedLookahead) && parsedLookahead > 0
        ? Math.round(parsedLookahead)
        : 0;

    return {
      enabled: inputEnabled.checked,
      inferenceBackend: selectBackend.value as InferenceBackendPreference,
      computeThrottleMode: selectComputeThrottle.value as ComputeThrottleMode,
      maxInferenceSpeed,
      maxDutyCyclePct,
      webgpuLowPower: inputWebgpuLowPower.checked,
      scanLookaheadMinutes,
      pauseScanWhenVideoPaused: inputPauseWhenVideoPaused.checked,
      sponsorThreshold: Number(sponsorThreshold.toFixed(2)),
      otherThreshold: Number(otherThreshold.toFixed(2)),
      autoAnalyzeOnOpen: inputAutoAnalyze.checked,
      pauseOnBattery: inputPauseOnBattery.checked,
      speculativePrefetch: inputSpeculativePrefetch.checked,
      skipOnSeekToSegment: inputSkipOnSeek.checked,
      showSkipNotice: inputShowSkipNotice.checked,
      advanceSkipNotice: inputAdvanceSkipNotice.checked,
      skipNoticeDurationBeforeSec,
      skipNoticeDurationSec,
      noticeVisibilityMode: selectNoticeVisibility.value as NoticeVisibilityMode,
      cacheTtlHours,
      categories,
    };
  }

  function renderHeadInfo(info: CustomHeadInfo): void {
    const sizeStr = formatSizeMb(info.sizeBytes);
    if (info.isCustom) {
      customHeadStatus.textContent = sizeStr ? `Custom: ${info.name} (${sizeStr})` : `Custom: ${info.name}`;
      customHeadStatus.className = "head-status-line is-custom";
      btnResetHead.classList.remove("hidden");
      btnResetHead.disabled = false;
    } else {
      const baseName = info.name?.trim() || "Built-in SponsorSkipperNet v1.2";
      customHeadStatus.textContent = sizeStr ? `${baseName} (${sizeStr})` : baseName;
      customHeadStatus.className = "head-status-line";
      btnResetHead.classList.add("hidden");
      btnResetHead.disabled = true;
    }
  }

  function renderModelInfo(info: GetModelInfoResponse | null): void {
    if (!info || !info.ok) {
      liveBackendStatus.textContent = info?.error ? `Error: ${info.error}` : "Idle";
      liveBackendStatus.className = info?.error ? "live-indicator is-error" : "live-indicator";
      if (info?.headInfo) renderHeadInfo(info.headInfo);
      return;
    }

    const readyText =
      info.encoderLoaded && info.headLoaded
        ? "Ready"
        : info.encoderLoaded || info.headLoaded
          ? "Partial"
          : "Idle";

    if (info.activeBackend === "webgpu") {
      liveBackendStatus.textContent = `WebGPU · ${readyText}`;
      liveBackendStatus.className = "live-indicator is-webgpu";
    } else if (info.activeBackend === "wasm") {
      liveBackendStatus.textContent = `CPU WASM · ${readyText}`;
      liveBackendStatus.className = "live-indicator is-wasm";
    } else {
      liveBackendStatus.textContent = `Uninitialized · ${readyText}`;
      liveBackendStatus.className = "live-indicator";
    }

    renderHeadInfo(info.headInfo);
  }

  async function refreshModelInfo(): Promise<void> {
    const resp = await sendRuntimeMessage<GetModelInfoResponse>({ type: "GET_MODEL_INFO" });
    renderModelInfo(resp);
  }

  function renderPills(status: AnalysisStatus): void {
    const modeLabel = status.acquisitionMode ? MODE_LABELS[status.acquisitionMode] : "";
    if (modeLabel) {
      modePill.textContent = modeLabel;
      modePill.classList.remove("hidden");
    } else {
      modePill.classList.add("hidden");
    }

    backendPill.classList.remove("hidden", "is-webgpu", "is-wasm", "is-loading", "is-error");
    if (status.phase === "error") {
      backendPill.textContent = "Error";
      backendPill.classList.add("is-error");
    } else if (status.fromCache && status.phase === "ready") {
      backendPill.textContent = "Cache";
    } else if (status.activeBackend === "webgpu") {
      backendPill.textContent = "WebGPU";
      backendPill.classList.add("is-webgpu");
    } else if (status.activeBackend === "wasm") {
      backendPill.textContent = "WASM";
      backendPill.classList.add("is-wasm");
    } else if (LOADING_PHASES.has(status.phase)) {
      backendPill.textContent = "Loading";
      backendPill.classList.add("is-loading");
    } else {
      backendPill.classList.add("hidden");
    }
  }

  function renderSegments(segments: SponsorSegment[]): void {
    const mediaKey = lastStatus?.mediaKey ?? "";
    if (mediaKey !== lastMediaKey) {
      lastMediaKey = mediaKey;
      expandedSegmentIds.clear();
      lastSegmentsRenderKey = "";
    }

    segmentsCount.textContent = `Detected Segments (${segments.length})`;
    const totalSaved = Math.round(
      segments.reduce((acc, s) => acc + Math.max(0, s.end - s.start), 0)
    );
    if (segments.length > 0 && totalSaved > 0) {
      segmentsSaved.textContent = `Save ${totalSaved}s`;
      segmentsSaved.classList.remove("hidden");
    } else {
      segmentsSaved.classList.add("hidden");
    }

    const sorted = [...segments].sort((a, b) => a.start - b.start);
    const showEmpty = sorted.length === 0 && lastStatus?.phase === "ready";
    const renderKey = [
      mediaKey,
      showEmpty ? "empty" : "list",
      ...sorted.map((seg) => {
        const action = currentSettings.categories[seg.category] ?? "disabled";
        return `${getSegmentKey(seg)}|${seg.start}|${seg.end}|${seg.confidence}|${action}`;
      }),
    ].join("\n");

    if (renderKey === lastSegmentsRenderKey) return;
    lastSegmentsRenderKey = renderKey;
    segmentsList.replaceChildren();

    if (sorted.length === 0) {
      segmentsEmpty.classList.toggle("hidden", !showEmpty);
      return;
    }
    segmentsEmpty.classList.add("hidden");

    for (const seg of sorted) {
      const segKey = getSegmentKey(seg);
      const meta = CATEGORY_MAP[seg.category];
      const action = currentSettings.categories[seg.category] ?? "disabled";
      const confPct = Math.round(seg.confidence * 100);

      const details = document.createElement("details");
      details.className = "seg-item";
      if (expandedSegmentIds.has(segKey)) details.open = true;
      details.addEventListener("toggle", () => {
        if (details.open) expandedSegmentIds.add(segKey);
        else expandedSegmentIds.delete(segKey);
      });

      const summary = document.createElement("summary");
      summary.className = "seg-summary";

      const left = document.createElement("span");
      left.className = "seg-left";

      const dot = document.createElement("span");
      dot.className = "seg-dot";
      dot.style.backgroundColor = meta?.color ?? "#00d400";

      const nameEl = document.createElement("span");
      nameEl.className = "seg-name";
      nameEl.textContent = meta?.shortName ?? seg.category;

      const confBadge = document.createElement("span");
      confBadge.className = "seg-conf-badge";
      confBadge.textContent = `${confPct}%`;

      const chevron = document.createElement("span");
      chevron.className = "seg-chevron";
      chevron.textContent = "▸";

      left.append(dot, nameEl, confBadge, chevron);

      const timeBtn = document.createElement("button");
      timeBtn.type = "button";
      timeBtn.className = "seg-time-btn";
      timeBtn.title = "Seek to segment start";
      timeBtn.textContent = `${formatTimeMMSS(seg.start)} - ${formatTimeMMSS(seg.end)}`;
      timeBtn.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        void sendToTab(activeTabId, { type: "SEEK_TO_TIME", time: seg.start });
      });

      summary.append(left, timeBtn);

      const body = document.createElement("div");
      body.className = "seg-body";

      const reason = document.createElement("div");
      reason.textContent = seg.reason.trim() || "Detected by local SponsorSkipperNet";

      const metaRow = document.createElement("div");
      metaRow.className = "seg-meta";

      const metaInfo = document.createElement("div");
      metaInfo.className = "seg-meta-info";

      const confEl = document.createElement("span");
      confEl.textContent = `Confidence ${confPct}%`;

      const ruleTag = document.createElement("span");
      ruleTag.className = "seg-rule-tag";
      ruleTag.textContent = ACTION_SHORT_LABELS[action];

      metaInfo.append(confEl, ruleTag);

      const jumpBtn = document.createElement("button");
      jumpBtn.type = "button";
      jumpBtn.className = "seg-jump-btn";
      jumpBtn.textContent = "Seek Here";
      jumpBtn.addEventListener("click", () => {
        void sendToTab(activeTabId, { type: "SEEK_TO_TIME", time: seg.start });
      });

      metaRow.append(metaInfo, jumpBtn);
      body.append(reason, metaRow);
      details.append(summary, body);
      segmentsList.appendChild(details);
    }
  }

  function renderUsageStats(stats: LocalUsageStats): void {
    statsSubtitle.textContent = `${stats.totalVideosScanned} scanned · ${formatElapsedDuration(stats.totalElapsedMs)} compute`;
    statScanned.textContent = formatAudioDuration(stats.totalAudioSecScanned);
    statSegments.textContent = String(stats.totalSegmentsFound);
    statSaved.textContent = formatAudioDuration(stats.totalTimeSavedSec);
  }

  async function refreshUsageStats(): Promise<void> {
    const resp = await sendRuntimeMessage<GetUsageStatsResponse>({ type: "GET_USAGE_STATS" });
    if (resp?.ok && resp.stats) renderUsageStats(resp.stats);
  }

  function renderProgressAndMetrics(status: AnalysisStatus): void {
    const duration =
      typeof status.duration === "number" && Number.isFinite(status.duration) ? status.duration : 0;
    const ranges = Array.isArray(status.scannedRanges) ? status.scannedRanges : [];
    const merged = duration > 0 ? mergeTimeRanges(ranges, duration) : mergeTimeRanges(ranges);
    const scannedSec = getTotalScannedSeconds(merged);
    const isLoading = LOADING_PHASES.has(status.phase);

    let computedPct: number | null = null;
    if (duration > 0 && scannedSec > 0) {
      computedPct = Math.max(0, Math.min(100, Math.round((scannedSec / duration) * 100)));
    } else if (typeof status.progress === "number" && Number.isFinite(status.progress)) {
      computedPct = Math.max(0, Math.min(100, Math.round(status.progress)));
    }

    if (isLoading || (duration > 0 && scannedSec > 0)) {
      progressWrap.classList.remove("hidden");
      if (isLoading && (computedPct === null || computedPct === 0)) {
        progressFill.classList.add("indeterminate");
        progressFill.classList.remove("is-complete");
        progressPct.textContent = "…";
      } else {
        const pct = computedPct ?? 0;
        progressFill.classList.remove("indeterminate");
        progressFill.classList.toggle("is-complete", pct >= 99 && status.phase === "ready");
        progressFill.style.width = `${pct}%`;
        progressPct.textContent = `${pct}%`;
      }
    } else {
      progressWrap.classList.add("hidden");
      progressFill.classList.remove("indeterminate", "is-complete");
    }

    const parts: string[] = [];
    if (duration > 0 && scannedSec > 0) {
      const shown = Math.min(scannedSec, duration);
      parts.push(`Scanned ${formatTimeMMSS(shown)} / ${formatTimeMMSS(duration)}`);
    }
    if (typeof status.videoElapsedMs === "number" && status.videoElapsedMs > 0) {
      parts.push(`Inference ${formatElapsedDuration(status.videoElapsedMs)}`);
    }

    if (parts.length === 0) {
      videoMetricsLine.classList.add("hidden");
    } else {
      videoMetricsLine.textContent = parts.join(" · ");
      videoMetricsLine.classList.remove("hidden");
    }
  }

  function renderVideoStatus(status: AnalysisStatus | null): void {
    lastStatus = status;
    if (isActiveSiteDisabled()) {
      renderSiteAccessUI();
      return;
    }
    if (!status) {
      videoEmptyState.classList.remove("hidden");
      videoContent.classList.add("hidden");
      return;
    }

    videoEmptyState.classList.add("hidden");
    videoContent.classList.remove("hidden");

    const titleText = status.title || "HTML5 Media";
    videoTitle.textContent = titleText;
    videoTitle.title = titleText;
    videoIds.textContent = status.hostname || "Local Media";

    renderPills(status);

    const phaseInfo = getPhaseDisplay(status.phase);
    statusLine.className = `status-line ${phaseInfo.tone}`.trim();
    statusBadge.textContent = phaseInfo.label;

    const msgText = status.message?.trim() ?? "";
    statusMessage.textContent = msgText && msgText !== phaseInfo.label ? `· ${msgText}` : "";
    statusMessage.title = msgText;

    renderProgressAndMetrics(status);

    if (status.phase === "error" && status.error) {
      errorBox.textContent = status.error;
      errorBox.classList.remove("hidden");
    } else {
      errorBox.classList.add("hidden");
    }

    btnReanalyze.disabled =
      !currentSettings.enabled ||
      isActiveSiteDisabled() ||
      status.phase === "loading_model" ||
      status.phase === "paused_on_battery";
    renderSegments(status.segments ?? []);
  }

  async function refreshActiveTabStatus(): Promise<void> {
    if (activeTabId === null || isActiveSiteDisabled()) {
      renderVideoStatus(null);
      return;
    }
    const resp = await sendRuntimeMessage<GetTabStatusResponse>({
      type: "GET_TAB_STATUS",
      tabId: activeTabId,
    });
    renderVideoStatus(resp?.ok && resp.status ? resp.status : null);
  }

  buildCategoryRulesUI();

  for (const btn of tabButtons) {
    btn.addEventListener("click", () => {
      switchTab(btn.dataset.tab as "tab-video" | "tab-settings");
    });
  }

  selectComputeThrottle.addEventListener("change", () => {
    updateComputeThrottleUI();
  });

  inputSponsorThreshold.addEventListener("input", () => {
    sponsorThresholdVal.textContent = Number(inputSponsorThreshold.value).toFixed(2);
    updateThresholdPresetHighlight();
  });

  for (const chip of thresholdPresets) {
    chip.addEventListener("click", () => {
      const val = Number(chip.dataset.threshold);
      if (Number.isFinite(val)) {
        inputSponsorThreshold.value = val.toFixed(2);
        sponsorThresholdVal.textContent = val.toFixed(2);
        updateThresholdPresetHighlight();
      }
    });
  }

  inputOtherThreshold.addEventListener("input", () => {
    otherThresholdVal.textContent = Number(inputOtherThreshold.value).toFixed(2);
  });

  masterEnabled.addEventListener("change", async () => {
    inputEnabled.checked = masterEnabled.checked;
    currentSettings = await saveSettings({ enabled: masterEnabled.checked });
    await broadcastSettingsToTabs(activeTabId, currentSettings);
    window.setTimeout(() => void refreshActiveTabStatus(), 180);
  });

  inputEnabled.addEventListener("change", () => {
    masterEnabled.checked = inputEnabled.checked;
  });

  btnEnableSite.addEventListener("click", async () => {
    if (!activeHostname || !isActiveSiteDisabled()) return;
    btnEnableSite.disabled = true;
    try {
      activeSitePolicy = await probeActiveTabSitePolicy(activeTabId);
      renderSiteAccessUI();
      if (activeSitePolicy.level === "disable") {
        return;
      }
      openSiteConfirmModal(activeHostname, activeSitePolicy);
    } finally {
      if (activeSitePolicy.level !== "disable") {
        btnEnableSite.disabled = false;
      }
    }
  });

  btnDisableSite.addEventListener("click", () => {
    if (activeHostname && isActiveSiteCustomEnabled()) {
      btnDisableSite.disabled = true;
      void disableSite(activeHostname, false).finally(() => {
        btnDisableSite.disabled = false;
      });
    }
  });

  btnConfirmCancel.addEventListener("click", () => {
    closeSiteConfirmModal();
  });

  btnConfirmEnable.addEventListener("click", () => {
    if (pendingEnableHostname) {
      void confirmEnableSite(pendingEnableHostname);
    }
  });

  siteConfirmModal.addEventListener("click", (event) => {
    if (event.target === siteConfirmModal) {
      closeSiteConfirmModal();
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !siteConfirmModal.classList.contains("hidden")) {
      event.preventDefault();
      closeSiteConfirmModal();
    }
  });

  btnReanalyze.addEventListener("click", async () => {
    btnReanalyze.disabled = true;
    await sendToTab(activeTabId, { type: "TRIGGER_REANALYZE", forceRefresh: true });
    window.setTimeout(() => void refreshActiveTabStatus(), 200);
  });

  btnImportHead.addEventListener("click", () => {
    inputCustomHead.value = "";
    inputCustomHead.click();
  });

  inputCustomHead.addEventListener("change", async () => {
    const file = inputCustomHead.files?.[0];
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".onnx") || file.size <= 0) {
      showToast("Please select a valid .onnx file", "err");
      return;
    }

    btnImportHead.disabled = true;
    btnResetHead.disabled = true;
    const prevText = customHeadStatus.textContent;
    customHeadStatus.textContent = "Validating and loading custom ONNX head...";

    try {
      const buffer = await file.arrayBuffer();
      const savedInfo = await saveCustomSponsorHead(file.name, buffer);
      const reloadResp = await sendRuntimeMessage<ReloadSponsorHeadResponse>({
        type: "RELOAD_SPONSOR_HEAD",
      });

      if (!reloadResp?.ok) {
        await clearCustomSponsorHead();
        await sendRuntimeMessage<ReloadSponsorHeadResponse>({ type: "RELOAD_SPONSOR_HEAD" });
        customHeadStatus.textContent = prevText ?? "Built-in SponsorSkipperNet v1.2";
        await refreshModelInfo();
        showToast(reloadResp?.error || "Invalid custom head; reverted to built-in", "err");
        return;
      }

      renderHeadInfo(reloadResp.headInfo ?? savedInfo);
      await refreshModelInfo();
      showToast("Loaded custom ONNX head and cleared old cache", "ok");
    } catch (err) {
      await clearCustomSponsorHead().catch(() => undefined);
      await sendRuntimeMessage<ReloadSponsorHeadResponse>({ type: "RELOAD_SPONSOR_HEAD" });
      await refreshModelInfo();
      showToast(`Import failed: ${err instanceof Error ? err.message : String(err)}`, "err");
    } finally {
      btnImportHead.disabled = false;
    }
  });

  btnResetHead.addEventListener("click", async () => {
    btnImportHead.disabled = true;
    btnResetHead.disabled = true;
    try {
      await clearCustomSponsorHead();
      const resp = await sendRuntimeMessage<ReloadSponsorHeadResponse>({
        type: "RELOAD_SPONSOR_HEAD",
      });
      if (resp?.ok) {
        if (resp.headInfo) renderHeadInfo(resp.headInfo);
        await refreshModelInfo();
        showToast("Restored built-in SponsorSkipperNet head", "ok");
      } else {
        showToast(resp?.error || "Failed to restore built-in head", "err");
      }
    } finally {
      btnImportHead.disabled = false;
    }
  });

  btnSaveSettings.addEventListener("click", async () => {
    const patch = readSettingsForm();
    currentSettings = await saveSettings(patch);
    populateSettingsForm(currentSettings);
    await broadcastSettingsToTabs(activeTabId, currentSettings);
    if (lastStatus) renderVideoStatus(lastStatus);
    showToast("Settings saved", "ok");
    window.setTimeout(() => void refreshActiveTabStatus(), 220);
  });

  btnClearCache.addEventListener("click", async () => {
    btnClearCache.disabled = true;
    const resp = await sendRuntimeMessage<{ ok: boolean }>({ type: "CLEAR_CACHE" });
    btnClearCache.disabled = false;
    showToast(resp?.ok ? "Local prediction cache cleared" : "Failed to clear cache", resp?.ok ? "ok" : "err");
  });

  btnResetStats.addEventListener("click", async () => {
    btnResetStats.disabled = true;
    const resp = await sendRuntimeMessage<GetUsageStatsResponse>({ type: "RESET_USAGE_STATS" });
    btnResetStats.disabled = false;
    if (resp?.ok) {
      renderUsageStats(resp.stats ?? createEmptyLocalStats());
      showToast("Local stats reset", "ok");
    } else {
      showToast("Failed to reset stats", "err");
    }
  });

  const tab = await getActiveTab();
  activeTabId = typeof tab?.id === "number" ? tab.id : null;
  activeHostname = extractSupportedHostname(tab?.url);

  currentSettings = await loadSettings();
  populateSettingsForm(currentSettings);
  if (activeHostname && isActiveSiteDisabled()) {
    activeSitePolicy = await probeActiveTabSitePolicy(activeTabId);
  }
  renderSiteAccessUI();

  await Promise.all([refreshActiveTabStatus(), refreshUsageStats(), refreshModelInfo()]);

  pollTimer = window.setInterval(() => {
    void refreshActiveTabStatus();
    void refreshUsageStats();
  }, 850);

  window.addEventListener("unload", () => {
    if (pollTimer !== null) window.clearInterval(pollTimer);
  });
}

void initPopup();
