/**
 * Chromium inference host: a Manifest V3 offscreen document created on demand
 * from the service worker, driven over runtime messages.
 */
import type { RuntimeRequest } from "../shared/messages";

const OFFSCREEN_DOCUMENT_PATH = "offscreen.html";

let creatingOffscreen: Promise<void> | null = null;

export function isOffscreenHostUrl(url: string): boolean {
  return url === chrome.runtime.getURL(OFFSCREEN_DOCUMENT_PATH);
}

export async function hasOffscreenDocument(): Promise<boolean> {
  const offscreenUrl = chrome.runtime.getURL(OFFSCREEN_DOCUMENT_PATH);

  if (typeof chrome.runtime.getContexts === "function") {
    const contexts = await chrome.runtime.getContexts({
      contextTypes: [chrome.runtime.ContextType.OFFSCREEN_DOCUMENT],
      documentUrls: [offscreenUrl],
    });
    return contexts.length > 0;
  }

  const globalClients = (
    globalThis as unknown as {
      clients?: { matchAll?: () => Promise<Array<{ url: string }>> };
    }
  ).clients;
  if (globalClients && typeof globalClients.matchAll === "function") {
    const matched = await globalClients.matchAll();
    return matched.some((c) => c.url === offscreenUrl);
  }

  return false;
}

async function ensureOffscreenDocument(): Promise<void> {
  if (await hasOffscreenDocument()) return;
  if (creatingOffscreen) {
    await creatingOffscreen;
    return;
  }

  creatingOffscreen = (async () => {
    try {
      const reasons = [chrome.offscreen.Reason.WORKERS];
      if ("BATTERY_STATUS" in chrome.offscreen.Reason) {
        reasons.push(chrome.offscreen.Reason.BATTERY_STATUS);
      }
      await chrome.offscreen.createDocument({
        url: OFFSCREEN_DOCUMENT_PATH,
        reasons,
        justification:
          "Run local ONNX sponsor detection and monitor battery power when requested",
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (!msg.toLowerCase().includes("only a single offscreen document")) {
        throw err;
      }
    } finally {
      creatingOffscreen = null;
    }
  })();

  await creatingOffscreen;
}

export async function closeInferenceHost(): Promise<void> {
  // Tears the offscreen document down so the next request recreates it with the
  // new power preference (WebGPU adapter selection is fixed at creation).
  try {
    if (typeof chrome.offscreen?.closeDocument === "function") {
      await chrome.offscreen.closeDocument();
    }
  } catch {
    // Ignore if already closed
  }
}

export async function forwardToOffscreen<T>(
  message: RuntimeRequest
): Promise<T> {
  await ensureOffscreenDocument();
  return new Promise<T>((resolve, reject) => {
    chrome.runtime.sendMessage(
      { ...message, target: "offscreen" },
      (response: T) => {
        if (chrome.runtime.lastError) {
          reject(
            new Error(
              chrome.runtime.lastError.message || "Local inference IPC failed"
            )
          );
          return;
        }
        resolve(response);
      }
    );
  });
}