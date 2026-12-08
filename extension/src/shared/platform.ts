/**
 * Build-time platform flag, injected by scripts/build.mjs
 * (`--firefox` => true, Chromium => false).
 *
 * It is a plain define-constant so esbuild can fold it away: the Gecko bundle
 * drops every `chrome.offscreen` branch, the Chromium bundle drops the
 * in-page inference host. Under vitest the flag defaults to false.
 */
declare const __SSN_FIREFOX__: boolean;

export const IS_FIREFOX: boolean =
  typeof __SSN_FIREFOX__ === "undefined" ? false : __SSN_FIREFOX__;