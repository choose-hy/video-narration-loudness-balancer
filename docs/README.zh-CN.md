# Video Narration Loudness Balancer 中文简介

VNLB 用于缓解影视解说、反应视频、混剪视频中“博主解说”和“原片声音”响度差异过大的问题。

它不是把所有声音拉到同一个 LUFS，也不是全局压缩器。VNLB 会尽量识别 `narrator`、`source`、`mixed`、`silence`、`unknown` 时间段，然后对 narrator/source 类别做统一增益偏移，保留原片片段内部动态。

## 安装

先安装 FFmpeg，然后：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -U pip
pip install -e ".[ui]"
vnlb doctor
```

## 快速使用

```bash
vnlb synthetic generate --output examples/synthetic/demo.wav
vnlb process examples/synthetic/demo.wav --mode narrator_reference --output-dir outputs/synthetic_smoke
python -m vnlb.app
```

可选 diarization：

```bash
pip install -e ".[ui,diarization]"
set HF_TOKEN=hf_xxx
```

## 局限性

- 这是 v0.1.0-alpha / public alpha，不是稳定版 1.0。
- 本项目不是通用声源分离器，也不承诺完全自动修好所有音量问题。
- alpha 阶段，不保证完美识别博主。
- pyannote.audio 可能需要 Hugging Face token，并且 diarization 结果可能需要手动修正。
- 长时间重叠说话很难从单条混合音轨中可靠分离。
- 视频抽取和重新封装需要本机安装 FFmpeg；FFmpeg 是外部依赖，本仓库不内置二进制。
- Demucs 只是可选实验模块，不在默认处理链路中，也不能可靠地区分“博主声音”和“影视人物声音”。
- 核心算法是类别级增益偏移，目标是保留 source 片段内部动态，而不是逐秒或逐段强行拉到同一响度。
- 不负责下载平台视频，不绕过 DRM。
- 不要提交真实影视片段、`.env` 或 token。
