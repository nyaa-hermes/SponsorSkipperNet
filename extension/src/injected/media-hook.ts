/**
 * Generic MAIN-world media observer for SponsorSkipperNet.
 *
 * Passively observes standard HTML5 Media Source Extensions (MSE) audio buffers
 * (`MediaSource.addSourceBuffer` / `SourceBuffer.appendBuffer`), network media
 * stream requests (`fetch` / `XMLHttpRequest` / `PerformanceResourceTiming`),
 * and SPA `history` transitions on any webpage without altering page playback
 * or relying on any platform-specific APIs.
 */

import { MEDIA_HOOK_CHANNEL } from "../shared/messages";

export { MEDIA_HOOK_CHANNEL };

const AUDIO_MIME_REGEX =
  /^(audio\/(mp4|webm|mpeg|mp3|ogg|aac|flac|wav|x-m4a|mp4a)|application\/octet-stream)/i;
const AUDIO_CODEC_HINT_REGEX = /(mp4a|opus|vorbis|aac|mp3|flac|ac-3|ec-3)/i;
const VIDEO_ONLY_MIME_REGEX = /^video\/.+(avc1|hev1|hvc1|vp0?8|vp0?9|av01)/i;
const AUDIO_URL_EXT_REGEX = /\.(m4s|m4a|aac|mp3|ogg|opus|webm|mp4|wav|flac)(\?|$)/i;
const AUDIO_URL_HINT_REGEX =
  /(?:[?&]mime=audio|[?&]itag=(?:139|140|141|249|250|251|256|258|327|328|380|599|600|774)(?:&|$)|\/audio\/)/i;
const ENCAPSULATED_STREAM_REGEX = /[?&](?:sabr|ump)=(?:1|true)(?:&|$)/i;
const NON_MEDIA_PATH_REGEX =
  /\/(?:log|logs|beacon|analytics|telemetry|metrics|report|pixel|collect|events?)(?:\/|$)/i;

const MAX_MSE_CHUNK_BYTES = 4 * 1024 * 1024; // Safety cap per appended chunk

function normalizeUrl(raw: string): string {
  if (!raw) return "";
  try {
    return new URL(raw, window.location.href).href;
  } catch {
    return raw;
  }
}

function isAudioMimeType(mime: string | null | undefined): boolean {
  if (!mime) return false;
  const lower = mime.toLowerCase().trim();
  if (lower.startsWith("audio/")) return true;
  if (VIDEO_ONLY_MIME_REGEX.test(lower) && !AUDIO_CODEC_HINT_REGEX.test(lower)) {
    return false;
  }
  return AUDIO_MIME_REGEX.test(lower) && AUDIO_CODEC_HINT_REGEX.test(lower);
}

function isLikelyMediaNetworkRequest(
  url: string,
  contentType?: string | null,
  rangeHeader?: string | null,
  method = "GET"
): boolean {
  const upperMethod = method.toUpperCase();
  if (upperMethod !== "GET" && upperMethod !== "HEAD") {
    return false;
  }
  if (
    !url ||
    url.startsWith("data:") ||
    url.startsWith("blob:") ||
    url.startsWith("chrome-extension:")
  ) {
    return false;
  }
  if (ENCAPSULATED_STREAM_REGEX.test(url)) {
    return false;
  }
  if (contentType) {
    const ct = contentType.toLowerCase();
    if (ct.includes("vnd.yt-ump") || ct.includes("x-protobuf")) {
      return false;
    }
    if (ct.startsWith("audio/")) return true;
    if (
      ct.startsWith("text/") ||
      ct.includes("json") ||
      ct.includes("javascript") ||
      ct.includes("image/") ||
      ct.includes("html") ||
      ct.includes("css") ||
      ct.includes("font") ||
      ct.includes("wasm")
    ) {
      return false;
    }
    if (ct.startsWith("video/") && AUDIO_URL_HINT_REGEX.test(url)) return true;
  }
  try {
    const pathname = new URL(url, window.location.href).pathname;
    if (NON_MEDIA_PATH_REGEX.test(pathname)) return false;
  } catch {
    // Ignore malformed URLs
  }
  if (AUDIO_URL_HINT_REGEX.test(url)) return true;
  if (AUDIO_URL_EXT_REGEX.test(url)) {
    // Avoid obvious video-only non-ranged container clips (`.mp4`/`.webm`) when MIME is absent.
    // Check only the pathname (never the hostname, which may contain "video" such as CDN domains)
    // and never drop DASH/audio extensions like `.m4s`, `.m4a`, `.aac`, `.opus`, `.flac`.
    try {
      const pathname = new URL(url, window.location.href).pathname;
      const isGenericVideoExt = /\.(mp4|webm)$/i.test(pathname);
      if (isGenericVideoExt && /video/i.test(pathname) && !/audio/i.test(pathname) && !rangeHeader) {
        return false;
      }
    } catch {
      // Ignore malformed URLs
    }
    return true;
  }
  return false;
}

function extractQueryRangeParam(url: string): string | null {
  try {
    const u = new URL(url, window.location.href);
    const r = u.searchParams.get("range");
    if (r && /^\d+-\d*$/.test(r.trim())) {
      return `bytes=${r.trim()}`;
    }
  } catch {
    // Ignore malformed URLs
  }
  return null;
}

function extractRequestRangeHeader(init?: RequestInit, input?: RequestInfo | URL): string | null {
  try {
    if (init?.headers) {
      const headers = new Headers(init.headers);
      const r = headers.get("range");
      if (r) return r;
    }
    if (typeof Request !== "undefined" && input instanceof Request) {
      const r = input.headers.get("range");
      if (r) return r;
    }
  } catch {
    // Ignore malformed headers
  }
  return null;
}

function postHookMessage(payload: Record<string, unknown>, transfer?: Transferable[]): void {
  try {
    if (transfer && transfer.length > 0) {
      window.postMessage({ channel: MEDIA_HOOK_CHANNEL, ...payload }, "*", transfer);
    } else {
      window.postMessage({ channel: MEDIA_HOOK_CHANNEL, ...payload }, "*");
    }
  } catch {
    // Ignore cross-realm postMessage errors
  }
}

function installMainWorldMediaHook(): void {
  const win = window as unknown as Record<string, unknown>;
  if (win.__ssnMediaHookInstalled) return;
  win.__ssnMediaHookInstalled = true;

  // 1. Hook MediaSource / ManagedMediaSource / SourceBuffer to capture MSE audio passively
  const sbMetaMap = new WeakMap<SourceBuffer, { id: number; mimeType: string; isAudio: boolean }>();
  let nextSbId = 1;

  const patchMediaSourceCtor = (ctor: typeof MediaSource | undefined): void => {
    if (!ctor || !ctor.prototype?.addSourceBuffer) return;
    const origAddSourceBuffer = ctor.prototype.addSourceBuffer;
    ctor.prototype.addSourceBuffer = function patchedAddSourceBuffer(
      this: MediaSource,
      mimeType: string
    ): SourceBuffer {
      const sb = origAddSourceBuffer.call(this, mimeType);
      const isAudio = isAudioMimeType(mimeType);
      const id = nextSbId++;
      sbMetaMap.set(sb, { id, mimeType, isAudio });
      if (isAudio) {
        postHookMessage({
          kind: "MSE_AUDIO_SOURCE_CREATED",
          sourceBufferId: id,
          mimeType,
          timestamp: Date.now(),
        });
      }
      return sb;
    };
  };

  if (typeof MediaSource !== "undefined") {
    patchMediaSourceCtor(MediaSource);
  }
  const managedMs = (window as unknown as { ManagedMediaSource?: typeof MediaSource })
    .ManagedMediaSource;
  if (managedMs && managedMs !== MediaSource) {
    patchMediaSourceCtor(managedMs);
  }

  if (typeof SourceBuffer !== "undefined" && SourceBuffer.prototype?.appendBuffer) {
    const origAppendBuffer = SourceBuffer.prototype.appendBuffer;
    SourceBuffer.prototype.appendBuffer = function patchedAppendBuffer(
      this: SourceBuffer,
      data: BufferSource
    ): void {
      const meta = sbMetaMap.get(this);
      if (meta?.isAudio && data && data.byteLength > 0 && data.byteLength <= MAX_MSE_CHUNK_BYTES) {
        try {
          const view =
            data instanceof ArrayBuffer
              ? new Uint8Array(data)
              : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
          const cloned = new Uint8Array(view.byteLength);
          cloned.set(view);
          postHookMessage(
            {
              kind: "MSE_AUDIO_CHUNK",
              sourceBufferId: meta.id,
              mimeType: meta.mimeType,
              buffer: cloned.buffer,
              byteLength: cloned.byteLength,
              timestamp: Date.now(),
            },
            [cloned.buffer]
          );
        } catch {
          // Never interfere with native playback appendBuffer
        }
      }
      return origAppendBuffer.call(this, data);
    };
  }

  // 2. Passively observe fetch() media URLs & byte-range metadata
  if (typeof window.fetch === "function") {
    const origFetch = window.fetch.bind(window);
    window.fetch = function patchedFetch(
      input: RequestInfo | URL,
      init?: RequestInit
    ): Promise<Response> {
      const rawReqUrl =
        typeof input === "string"
          ? input
          : input instanceof URL
            ? input.href
            : input?.url ?? "";
      const reqUrl = normalizeUrl(rawReqUrl);
      const reqMethod = (
        init?.method ??
        (typeof Request !== "undefined" && input instanceof Request ? input.method : "GET")
      ).toUpperCase();
      const reqRange = extractRequestRangeHeader(init, input) ?? extractQueryRangeParam(reqUrl);
      const requestStartedAt = Date.now();
      const promise = origFetch(input, init);

      if (reqMethod === "GET" || reqMethod === "HEAD") {
        promise
          .then((resp) => {
            if (resp.status < 200 || resp.status >= 400) return;
            const finalUrl = normalizeUrl(resp.url || reqUrl);
            const contentType = resp.headers?.get("content-type") ?? "";
            const contentRange = resp.headers?.get("content-range") ?? "";
            const contentLength = resp.headers?.get("content-length") ?? "";
            const acceptRanges = resp.headers?.get("accept-ranges") ?? "";

            if (isLikelyMediaNetworkRequest(finalUrl, contentType, reqRange, reqMethod)) {
              postHookMessage({
                kind: "NETWORK_AUDIO_URL",
                url: finalUrl,
                method: reqMethod,
                requestRange: reqRange ?? "",
                contentType,
                contentRange,
                contentLength: contentLength ? Number.parseInt(contentLength, 10) : 0,
                acceptRanges,
                status: resp.status,
                requestStartedAt,
                timestamp: Date.now(),
              });
            }
          })
          .catch(() => undefined);
      }

      return promise;
    };
  }

  // 3. Passively observe XMLHttpRequest media URLs & Range headers (on HEADERS_RECEIVED or load)
  if (typeof XMLHttpRequest !== "undefined" && XMLHttpRequest.prototype) {
    const xhrMetaMap = new WeakMap<
      XMLHttpRequest,
      { url: string; method: string; requestRange: string; requestStartedAt: number; reported: boolean }
    >();
    const origOpen = XMLHttpRequest.prototype.open;
    const origSetHeader = XMLHttpRequest.prototype.setRequestHeader;
    const origSend = XMLHttpRequest.prototype.send;

    XMLHttpRequest.prototype.open = function patchedOpen(
      this: XMLHttpRequest,
      method: string,
      url: string | URL,
      ...rest: unknown[]
    ): void {
      const urlStr = normalizeUrl(typeof url === "string" ? url : url.href);
      xhrMetaMap.set(this, {
        url: urlStr,
        method: String(method || "GET").toUpperCase(),
        requestRange: extractQueryRangeParam(urlStr) ?? "",
        requestStartedAt: Date.now(),
        reported: false,
      });
      return (origOpen as (...args: unknown[]) => void).call(this, method, url, ...rest);
    };

    XMLHttpRequest.prototype.setRequestHeader = function patchedSetRequestHeader(
      this: XMLHttpRequest,
      name: string,
      value: string
    ): void {
      const meta = xhrMetaMap.get(this);
      if (meta && name.toLowerCase() === "range") {
        meta.requestRange = value;
      }
      return origSetHeader.call(this, name, value);
    };

    XMLHttpRequest.prototype.send = function patchedSend(
      this: XMLHttpRequest,
      body?: Document | XMLHttpRequestBodyInit | null
    ): void {
      const meta = xhrMetaMap.get(this);
      if (meta) {
        meta.requestStartedAt = Date.now();
        const reportXhr = (): void => {
          if (meta.reported) return;
          if (this.readyState < 2) return;
          if (this.status < 200 || this.status >= 400) return;
          meta.reported = true;
          try {
            const finalUrl = normalizeUrl(this.responseURL || meta.url);
            const contentType = this.getResponseHeader("content-type") ?? "";
            const contentRange = this.getResponseHeader("content-range") ?? "";
            const contentLength = this.getResponseHeader("content-length") ?? "";
            const acceptRanges = this.getResponseHeader("accept-ranges") ?? "";

            if (isLikelyMediaNetworkRequest(finalUrl, contentType, meta.requestRange, meta.method)) {
              postHookMessage({
                kind: "NETWORK_AUDIO_URL",
                url: finalUrl,
                method: meta.method,
                requestRange: meta.requestRange,
                contentType,
                contentRange,
                contentLength: contentLength ? Number.parseInt(contentLength, 10) : 0,
                acceptRanges,
                status: this.status,
                requestStartedAt: meta.requestStartedAt,
                timestamp: Date.now(),
              });
            }
          } catch {
            // Ignore header inspection failures on opaque responses
          }
        };

        this.addEventListener("readystatechange", reportXhr);
        this.addEventListener("load", reportXhr, { once: true });
      }
      return origSend.call(this, body);
    };
  }

  // 4. Passive PerformanceResourceTiming observer catches direct/pre-hooked media requests
  try {
    if (typeof PerformanceObserver !== "undefined") {
      const seenPerfUrls = new Set<string>();
      const handleEntry = (entry: PerformanceEntry): void => {
        const res = entry as PerformanceResourceTiming;
        const initType = (res.initiatorType || "").toLowerCase();
        if (
          initType === "beacon" ||
          initType === "img" ||
          initType === "script" ||
          initType === "css" ||
          initType === "link"
        ) {
          return;
        }
        const url = res.name;
        if (!url || seenPerfUrls.has(url)) return;
        if (!isLikelyMediaNetworkRequest(url, null, extractQueryRangeParam(url))) return;
        seenPerfUrls.add(url);
        if (seenPerfUrls.size > 200) {
          const first = seenPerfUrls.values().next().value;
          if (first) seenPerfUrls.delete(first);
        }
        const now = Date.now();
        const perfStart =
          typeof performance !== "undefined" && Number.isFinite(performance.timeOrigin)
            ? Math.min(now, Math.round(performance.timeOrigin + res.startTime))
            : now;
        postHookMessage({
          kind: "NETWORK_AUDIO_URL",
          url,
          method: "GET",
          requestRange: extractQueryRangeParam(url) ?? "",
          contentType: "",
          contentRange: "",
          contentLength: Math.max(0, res.encodedBodySize || res.transferSize || 0),
          acceptRanges: "",
          status: 200,
          requestStartedAt: perfStart,
          timestamp: now,
        });
      };

      const po = new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) {
          handleEntry(entry);
        }
      });
      po.observe({ type: "resource", buffered: true });
    }
  } catch {
    // Ignore unsupported PerformanceObserver options
  }

  // 5. Passive SPA navigation observer (history.pushState / replaceState)
  try {
    if (typeof history !== "undefined") {
      const origPush = history.pushState.bind(history);
      const origReplace = history.replaceState.bind(history);
      let lastHref = window.location.href;

      const notifyIfChanged = (method: "pushState" | "replaceState"): void => {
        if (window.location.href !== lastHref) {
          lastHref = window.location.href;
          postHookMessage({
            kind: "URL_CHANGED",
            method,
            href: lastHref,
            timestamp: Date.now(),
          });
        }
      };

      history.pushState = function patchedPushState(...args: Parameters<History["pushState"]>) {
        const res = origPush(...args);
        notifyIfChanged("pushState");
        return res;
      };
      history.replaceState = function patchedReplaceState(
        ...args: Parameters<History["replaceState"]>
      ) {
        const res = origReplace(...args);
        notifyIfChanged("replaceState");
        return res;
      };

      window.addEventListener("popstate", () => {
        lastHref = window.location.href;
      });
      window.addEventListener("hashchange", () => {
        lastHref = window.location.href;
      });

      // Also forward framework-level SPA navigation completion events (e.g. YouTube yt-navigate-finish)
      window.addEventListener("yt-navigate-finish", () => {
        lastHref = window.location.href;
        postHookMessage({
          kind: "URL_CHANGED",
          method: "navigate",
          href: lastHref,
          timestamp: Date.now(),
        });
      });
    }
  } catch {
    // Ignore restricted history APIs
  }
}

installMainWorldMediaHook();
