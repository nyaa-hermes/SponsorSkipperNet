<div align="center">

![icon](./extension/public/icons/icon128.png)

# SponsorSkipperNet

本地音频时间片段定位模型 & 浏览器插件——听声音识别并标记/跳过视频中的口播广告等片段。

[![License: MIT](https://img.shields.io/badge/License-MIT-0ea5e9.svg)](LICENSE)
[![Model: v1.2 (34.7 MiB)](https://img.shields.io/badge/Model-v1.2%20(34.7%20MiB)-10b981.svg)](MODEL_CARD.md)

[English](README.md) · **简体中文**

[模型版本](#模型版本与评测) · [网站适配与合规](#网站适配与合规说明) · [快速开始](#快速开始) · [网站策略声明](#网站识别与策略声明) · [文档](#文档)

<img width="1817" height="1337" alt="image" src="https://github.com/user-attachments/assets/21c84d2d-6938-4565-b42d-65321499859c" />

</div>

---

**SponsorSkipperNet** 既是一个 Chrome 浏览器插件，也是一个基于 **SenseVoice Encoder**、在数千小时中英文混合社区标注数据上训练的纯音频时间片段定位模型。

推理完全在本地设备上运行，不依赖云端 API 或社区数据库查表——新发布的视频也能直接识别，且不会上传任何音视频或浏览数据。

## 核心能力

- **5 类片段识别与时间轴标记**：直接从音频中定位 **片头（`intro`）**、**片尾（`outro`）**、**口播广告（`sponsor`，默认自动跳过）**、**自我推广（`selfpromo`）** 和 **互动提醒（`interaction`）**，并在视频进度条上标色展示。
- **可自定义规则与防误跳**：每类片段均可独立设置为自动跳过、弹窗提示、仅高亮或关闭；自动跳过后支持一键撤销。
- **离线命令行工具**：除浏览器插件外，还提供独立 CLI，可直接分析本地音视频文件并导出 JSON、SRT 字幕或 FFmpeg 章节（见 [inference/README.md](inference/README.md)）。

## 模型版本与评测

模型目前提供以下规格：

- **`v1.2`（插件默认内置）**：最新轻量级纯音频模型（在 40k 视频上经 22.8k 步 Stage-2 比特精确混合 Q4/Q8 QAT 蒸馏的 14 层 SenseVoice Encoder + 5 层 SwiGLU RoPE Conformer & 10 通道对称边界对比特征 + 精确 Q4-QAT 混合 Soup 检测头，权重体积 **`34.66 MiB`**，插件总大小约 `38 MiB`），在保持 1/5 体积的前提下，默认误跳率骤降至 **`0.68%`**（较 `v1.1` 降 3.2×），峰值 F1、平均 IoU 与起止边界精度全面超越 166 MB 70 层参考模型。
- **`v1-full`**：原始 70 层 SenseVoice Encoder 参考模型（约 `166 MB`），适合作为基准参考或离线蒸馏教师。

在冻结的 **1,249 个未见创作者视频**（训练集与验证集创作者零重叠）上的同口径实测表现：

| 版本 | 权重大小 | 口播广告精确率 / 召回率 | Segment F1（`th=0.85`） | 无广告误报率 | 结束边界误差 |
| --- | --- | --- | --- | --- | --- |
| **`v1.2`**（默认） | `34.66 MiB` | **`98.2%` / `83.8%`** | **`0.9043`**（峰值 **`0.9108`**） | **`0.68%`**（严格模式 `@0.90` **`0.34%`**） | **`0.68s`**（mIoU **`94.1%`**） |
| `v1.1`（旧版） | `34.59 MiB` | `96.6%` / `84.2%` | `0.8994`（峰值 `0.9026`） | `2.20%`（严格模式 `@0.90` `0.34%`） | `0.72s`（mIoU `93.7%`） |
| **`v1-full`**（70L 参考） | `~166 MB` | `97.8%` / `85.0%` | `0.9095`（`@0.88`） | `0.85%` | `0.89s`（mIoU `93.7%`） |

完整的分项指标、模型架构与局限性请参阅 [MODEL_CARD.md](MODEL_CARD.md)。

## 网站适配与合规说明

浏览器插件主要面向 **YouTube** 开发，默认也仅在 YouTube 上启用（其他站点需在扩展弹窗中手动开启）。

得益于纯音频模型识别的设计，插件只需要获取视频音频即可工作，因此并没有硬编码绑定某个网站，而是实现了一套**启发式扫描音频与视频进度条的机制**。对于绝大多数使用 HTML5 `<video>` / `<audio>` 播放音视频的流媒体网站（如 Vimeo、在线课程、播客等），手动开启后通常都能正常工作。

> [!WARNING]
> **请勿在限制较严格的中国大陆流媒体网站使用**
>
> 对于优酷、Bilibili 等较为严格的大陆流媒体平台，即使通用启发式机制碰巧能够正常识别和运行，也**千万不要在这些网站上使用本插件**，以避免触碰相关法律问题、平台服务条款争议或账号风控。

出于合规与尊重站点意愿的考虑，如果网站开发者不希望有人在自己的网站上使用此插件，可以在页面中声明全局变量，让插件拒绝在你的网站上被启用，或在用户启用前显示风险提示（详见下方[网站识别与策略声明](#网站识别与策略声明)）。

## 可被检测的部分

`window.__SPONSOR_SKIPPER_NET__` 标记和站点策略协议都已删除：网页既读不到标记，也无法阻止启用。
仍有一处可观测痕迹是刻意保留的——注入到页面 MAIN world 的钩子会通过 `window.postMessage`，
在内置通道 `SPONSOR_SKIPPER_NET_MEDIA_HOOK_V1` 上转发媒体事件。因此监听 `message` 事件的网页
仍能推断出插件正在运行；但它读不到检测到了什么，也拿不到任何设置。这个通道名是 `injected.js`
与 `content.js` 之间的传输协议，改名是有意的破坏性变更，不会随版本随手改。

## 快速开始

### 浏览器插件（Chrome / Edge / Brave）

1. 从 [GitHub Releases](../../releases) 下载 `sponsorskippernet-chrome-*.zip` 并解压。
2. 打开 `chrome://extensions`，开启**开发者模式**，点击**加载已解压的扩展程序**并选择解压目录。

<details>
<summary>从源码构建</summary>

```bash
node scripts/sync-weights.mjs
cd extension && pnpm install && pnpm build
```

在 `chrome://extensions` 中加载 `extension/dist` 即可。

</details>

## 文档

- [MODEL_CARD.md](MODEL_CARD.md)：模型详情、完整评测指标与局限性
- [docs/architecture.md](docs/architecture.md)：音频捕获、进度条定位与防误跳架构
- [docs/training.md](docs/training.md)：自定义数据集训练与 ONNX 导出
- [inference/README.md](inference/README.md)：离线命令行（CLI）用法
- [weights/README.md](weights/README.md)：预训练权重说明
- [PRIVACY.md](PRIVACY.md)：隐私政策

## License

[MIT License](LICENSE)
