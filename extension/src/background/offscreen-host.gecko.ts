/**
 * Gecko inference host: Firefox has no offscreen documents, so the persistent
 * background page imports the ONNX runtime directly and answers inference
 * requests in-process (no runtime message round-trip — a page cannot message
 * itself).
 */
import type { RuntimeRequest } from "../shared/messages";
import { handleOffscreenRequest } from "../offscreen/index";

export function isOffscreenHostUrl(_url: string): boolean {
  // No separate host document exists; battery broadcasts never originate here.
  return false;
}

export async function hasOffscreenDocument(): Promise<boolean> {
  return true;
}

export async function closeInferenceHost(): Promise<void> {
  // Nothing to tear down: inference runs in this page and ONNX sessions are
  // created with the requested execution provider on the next call.
}

export async function forwardToOffscreen<T>(
  message: RuntimeRequest
): Promise<T> {
  const response = await handleOffscreenRequest({
    ...message,
    target: "offscreen",
  });
  return response as T;
}