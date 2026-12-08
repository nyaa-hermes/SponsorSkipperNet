<div align="center">

![icon](./extension/public/icons/icon128.png)

# SponsorSkipperNet

Local pure-audio temporal segment localization model & browser extension for marking and skipping in-video sponsor segments.

[![License: MIT](https://img.shields.io/badge/License-MIT-0ea5e9.svg)](LICENSE)
[![Model: v1.2 (34.7 MiB)](https://img.shields.io/badge/Model-v1.2%20(34.7%20MiB)-10b981.svg)](MODEL_CARD.md)

**English** · [简体中文](README.zh-CN.md)

[Models & Benchmarks](#models--benchmarks) · [Site Compatibility & Compliance](#site-compatibility--compliance) · [Quick Start](#quick-start) · [Site Policy](#website-detection--policy) · [Docs](#docs)

<img width="1817" height="1337" alt="image" src="https://github.com/user-attachments/assets/2297d96d-df03-41ac-8c9c-9fe6803bfcf7" />

</div>

---

**SponsorSkipperNet** is both a Chromium browser extension and a pure-audio temporal segment localization model built on **SenseVoice Encoder**, trained on thousands of hours of mixed Chinese and English community-annotated data.

All inference runs locally on your device without external APIs or crowdsourced lookup databases — newly published videos work right away, and no audio or browsing data ever leaves your device.

## Features

- **5-category timeline localization**: detects **intros** (`intro`), **outros** (`outro`), **sponsor reads** (`sponsor`, auto-skip by default), **self-promotions** (`selfpromo`), and **interaction reminders** (`interaction`) directly from audio and marks them on the video progress bar.
- **Per-category rules & guardrails**: configure each category as auto-skip, prompt, highlight, or disabled, with one-click Undo after skipping.
- **Offline CLI**: analyze local audio/video files from the command line and export JSON, SRT subtitles, or FFmpeg chapters (see [inference/README.md](inference/README.md)).

## Models & Benchmarks

Two model tiers are available:

- **`v1.2`** *(bundled by default)*: our latest lightweight pure-audio model (14-layer SenseVoice Encoder trained with 22.8k-step Stage-2 bit-exact mixed Q4/Q8 QAT distillation over 40k videos + 5-layer SwiGLU RoPE Conformer head with 10-ch symmetric/local-contrast cues and bit-exact Q4-QAT hybrid soup, **`34.66 MiB`** total weights, `~38 MiB` extension package) — matching or surpassing the 166 MB 70-layer reference on Peak F1, Mean IoU, Start/End MAE, and Ad-Free FPR at **1/5 the size**.
- **`v1-full`**: the original 70-layer SenseVoice Encoder reference model (`~166 MB`) for offline inference and distillation.

Evaluated on the same frozen **1,249 unseen-creator videos** (zero creator overlap between training and validation):

| Variant | Weight Size | Sponsor Precision / Recall | Segment F1 (`th=0.85`) | Ad-Free FPR | End-Boundary Error |
| --- | --- | --- | --- | --- | --- |
| **`v1.2`** (default) | `34.66 MiB` | **`98.2%` / `83.8%`** | **`0.9043`** (**`0.9108`** peak) | **`0.68%`** (**`0.34%`** @0.90) | **`0.68s`** (**`94.1%`** mIoU) |
| `v1.1` (previous) | `34.59 MiB` | `96.6%` / `84.2%` | `0.8994` (`0.9026` peak) | `2.20%` (`0.34%` @0.90) | `0.72s` (`93.7%` mIoU) |
| **`v1-full`** (70L ref) | `~166 MB` | `97.8%` / `85.0%` | `0.9095` (`@0.88`) | `0.85%` | `0.89s` (`93.7%` mIoU) |

See [MODEL_CARD.md](MODEL_CARD.md) for full benchmarks, per-category metrics, architecture details, and limitations.

## Site Compatibility & Compliance

The browser extension is built primarily for **YouTube**, and only YouTube is enabled by default (all other websites are disabled until you explicitly opt in from the popup).

Because SponsorSkipperNet detects segments purely from audio, it does not bind to a single platform. Instead, it uses a **heuristic audio-capture and progress-bar discovery pipeline**, which allows it to work on most streaming websites that play media with standard HTML5 `<video>` / `<audio>` elements (such as Vimeo, online courses, and podcasts) once enabled.

> [!WARNING]
> **Do not use on strict Mainland China streaming platforms**
>
> For platforms with stricter legal and anti-tampering enforcement (such as Youku or Bilibili), **please do not use this extension even if the generic heuristic happens to work**, so as to avoid potential legal/ToS issues and account risk-control penalties.

For compliance and to respect site owners' wishes, website developers who do not want SponsorSkipperNet used on their site can declare a global policy variable to prevent activation or display a risk warning before enabling (see [Website Detection & Policy](#website-detection--policy) below).

## Quick Start

### Browser Extension (Chrome / Edge / Brave)

1. Download `sponsorskippernet-chrome-*.zip` from [GitHub Releases](../../releases) and unzip it.
2. Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and select the extracted folder.


<details>
<summary>Build from source (Chromium)</summary>

```bash
node scripts/sync-weights.mjs
cd extension
pnpm install && pnpm build
```

Load `extension/dist` in `chrome://extensions`.

</details>

### Firefox (Gecko)

A Gecko build shares the same source. Firefox has no offscreen documents, so the
local inference host runs inside the persistent background page instead.

```bash
node scripts/sync-weights.mjs
cd extension
pnpm build:firefox     # -> extension/dist-firefox
npx web-ext lint --source-dir=dist-firefox
```

Load it temporarily via `about:debugging#/runtime/this-firefox` -> **Load
Temporary Add-on** -> pick `dist-firefox/manifest.json`. Requires Firefox 140+
(Manifest V3 `world: "MAIN"` content scripts land in 128; the Gecko data
consent block needs 140).


## Website Detection & Policy

Websites can detect SponsorSkipperNet and declare a site-level policy using global variables on `window`:

- **Detect extension**: when SponsorSkipperNet is active on a page, `window.__SPONSOR_SKIPPER_NET__` is set to `{ active: true, version }`.
- **Not recommended (yellow risk warning when enabling)**:
  ```js
  window.__SPONSOR_SKIPPER_NET_POLICY__ = "warn";
  // Or with a custom message:
  window.__SPONSOR_SKIPPER_NET_POLICY__ = {
    mode: "warn",
    reason: "Optional message shown to the user",
  };
  ```
- **Disable extension (block activation on your site)**:
  ```js
  window.__SPONSOR_SKIPPER_NET_POLICY__ = "disable";
  // Or with a custom message:
  window.__SPONSOR_SKIPPER_NET_POLICY__ = {
    mode: "disable",
    reason: "Optional message shown to the user",
  };
  ```

## Docs

- [MODEL_CARD.md](MODEL_CARD.md): model details, full benchmarks, and limitations
- [docs/architecture.md](docs/architecture.md): audio capture, timeline overlay, and playback guardrails
- [docs/training.md](docs/training.md): training and ONNX export on custom datasets
- [inference/README.md](inference/README.md): offline CLI usage
- [weights/README.md](weights/README.md): pretrained weight files
- [PRIVACY.md](PRIVACY.md): privacy policy

## License

[MIT License](LICENSE)