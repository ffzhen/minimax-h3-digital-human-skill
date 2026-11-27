# MiniMax H3 1080p 数字人一键工作流 & Agent Skill

> 基于黄小木（`@ai_xiaomu`）的 MiniMax H3 开源方案整理与工程化封装。
> 适用于 **Google Colab（L4 24GB / A100 40GB，需 Google AI Ultra 或 Colab Pro+ 账号）**、AutoDL 及本地高显存显卡。

本仓库同时提供两种使用方式：
1. **零代码纯浏览器版**：只需把 `assets/MiniMax_H3_Colab_Digital_Human.ipynb` 上传到 Google Colab，依次点击运行 Cell 1 → Cell 7，即可直接生成并下载 `768×1344` 原声回贴数字人视频；
2. **进阶 1080p 超分 + Agent Skill 全自动版**：装进 Claude Code / Codex / OpenCode（或直接命令行运行），一键完成「自动裁 2.5s 参考视频 → 首尾双锁帧防推镜 → 长音频静音切段批跑 → 本地去花斑 + RealESRGAN 1080p 超分」。

---

## 环境限定与前提条件

| 使用路径 | 必须满足的环境条件 | 最终成片 |
|---|---|---|
| **纯浏览器零代码版** | **Google AI Ultra**（或 Colab Pro+）账号 + 任意电脑浏览器（Mac / Windows 均可，本机零安装）+ 可访问 Google Colab | `768×1344` 无损原声回贴 MP4 |
| **进阶 1080p 超分 + Agent Skill 版** | 上述基础上，本机需 **Python 3.10+ / ffmpeg / curl**；超分推荐 **Apple Silicon Mac（M1–M4 MPS）** 或 **NVIDIA GPU**（CPU 也可跑但较慢）；可访问 GitHub（首次自动下载 ~64MB 超分权重） | `1080×1920` 去花斑超分旗舰成片 + 自动长口播切段 + Agent 一句话出片 |

---

## 目录结构

```text
minimax-h3-digital-human-skill/
├── SKILL.md                                   # Agent Skill 规范入口（Claude Code / Codex / OpenCode）
├── requirements.txt                           # 本机脚本 Python 依赖
├── assets/
│   └── MiniMax_H3_Colab_Digital_Human.ipynb   # 7 单元格一键 Google Colab Notebook
├── references/
│   └── prompt-templates.md                    # 4 套实测防翻车提示词模板
└── scripts/
    ├── check_env.py                           # 本机依赖一键预检
    ├── trim_ref_video.py                      # 自动扫描并裁剪 2.5s / 60 帧黄金参考视频（提速 45%）
    ├── generate_h3.py                         # 全自动 API 批跑（首尾双锁帧、长音频切段、502 重试、原声回贴、抽帧质检）
    └── upscale_clean_1080p.py                 # 本地 hqdn3d 去花斑 + RealESRGAN_x2plus 1080p 超分
```

---

## 快速上手（零代码纯浏览器版）

1. 下载本仓库中的 [`assets/MiniMax_H3_Colab_Digital_Human.ipynb`](assets/MiniMax_H3_Colab_Digital_Human.ipynb)。
2. 用 **Google AI Ultra**（或 Colab Pro+）账号打开 [Google Colab](https://colab.research.google.com/)，点击 **文件 → 上传笔记本**。
3. 点击 **代码执行程序 → 更改运行时类型**：选择 **L4 GPU** 或 **A100 GPU**。
   - **选 A100 时务必关闭 `High-RAM` 开关**（标准 A100 已自带 83.5GB 系统内存，关掉可秒连，避免 `AssignFailure [4]`）。
4. 依次点击运行 **Cell 1 → Cell 4**（挂载网盘、安装 ComfyUI、自动下载 ~42GB 量化模型五件套、启动后端）。
5. 到 **Cell 5**，勾选 `UPLOAD_REF_VIDEO = True`，运行并上传：**① 正面半身照 → ② 5~14 秒干声配音 → ③ 2.5 秒无音轨本人说话视频**。
6. 到 **Cell 6**，选 `MODE = 2_照片+参考视频+配音`、粘贴 [`references/prompt-templates.md`](references/prompt-templates.md) 里的提示词模板，运行生成（原场景口播勾选 `ANCHOR_FIRST_FRAME = True`，换场景取消勾选）。
7. 到 **Cell 7**，一键下载单条成片或拼接多段长口播。

---

## 进阶用法（本机 1080p 超分 + 命令行 / Agent Skill）

### 1. 安装本机依赖（推荐独立虚拟环境）

```bash
# macOS 安装 ffmpeg（Windows 可用 winget install Gyan.FFmpeg）
brew install ffmpeg

# 创建独立虚拟环境并安装 Python 依赖（Python 3.10+）
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3 秒环境自检
python3 scripts/check_env.py
```

### 2. 三行命令跑完 1080p 完整流水线

```bash
# 1) 把手机拍的任意长视频自动裁成 2.5s / 60 帧黄金参考视频（提速 40%~45%）
python3 scripts/trim_ref_video.py --input raw_talking.mp4 --output ref_2.5s.mp4 --auto

# 2) 连上 Colab Cell 4 的公网地址，自动切段批跑 + 首尾双锁帧 + 原声回贴 + 抽帧质检
python3 scripts/generate_h3.py \
  --base-url "https://你的Cell4地址.trycloudflare.com" \
  --mode desk \
  --resolution 768x1344 \
  --portrait portrait.jpg \
  --ref-video ref_2.5s.mp4 \
  --audio voice.wav \
  --auto-split --max-seg-sec 10.0 \
  --prompt "参考<Video 1>中人物的微表情、眼神、嘴型习惯和自然说话姿态。固定机位，镜头不动，保持<Picture 1>原来的构图、距离、衣着、光线与背景。人物面向镜头自然口播，眼神柔和直视镜头，自然眨眼和轻微点头，像跟朋友聊天一样自然放松，绝不把手举到镜头前。嘴型随语音清晰自然开合，画面高清写实稳定，肤质与发丝细节清晰，无字幕，无水印。" \
  --out-dir ./outputs \
  --name demo_01

# 3) 本地去花斑 + RealESRGAN_x2plus 超分到 1080x1920（首次运行自动下载 ~64MB 权重）
python3 scripts/upscale_clean_1080p.py \
  --input ./outputs/demo_01_final.mp4 \
  --output ./outputs/demo_01_1080p_clean.mp4 \
  --audio voice.wav
```

### 3. 安装为 Agent Skill（Claude Code / Codex / OpenCode）

```bash
# 示例：安装到 Claude Code 全局 skills 目录
cp -r . ~/.claude/skills/minimax-h3-digital-human
```

安装后直接在对话中丢给 AI 一张照片、一段原视频和一段干声配音，说明你想要的场景（固定机位 / 咖啡馆换景 / 双人小剧场 / B-roll 空镜）即可全自动执行。

---

## 云端模型清单（`Comfy-Org/MiniMax-H3`）

| 组件 | 推荐文件 | 体积 |
|---|---|---:|
| 主模型（Ref2VA） | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | 20.97 GB |
| 加速 LoRA | `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` | 1.96 GB |
| 文本编码器 | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15.69 GB |
| 视频 VAE | `minimax_h3_video_vae_int8_convrot.safetensors` | 2.81 GB |
| 音频 VAE | `minimax_h3_audio_vae_fp32.safetensors` | 0.61 GB |

## License

MIT License · Made by **甄菲 AGENT**
