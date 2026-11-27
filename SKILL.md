---
name: minimax-h3-digital-human
description: >-
  用 MiniMax H3（ComfyUI 原生 Ref2VA + AddGuide + 4 步 Turbo LoRA）在 Google Colab（L4 / A100，适合 Google AI Ultra / Colab Pro+ 账号）或 AutoDL / 本地显卡上生成高相似度 1080p 数字人短视频与多场景实拍感镜头。当用户说「生成数字人」「用 MiniMax H3 做口播」「换场景拍一条数字人」「把长视频精简成 2.5 秒参考视频」「给数字人去花斑超分 1080p」「在 Colab L4/A100 或 AutoDL 跑 H3」时触发。内置小白零基础环境预检、2.5 秒 60 帧黄金参考视频自动裁剪（提速 40%~45%）、4 大实测场景模式（原场景首尾双锁帧口播 / 瞬移换景 / 双人小剧场原生对话 / 纯文生 B-roll 空镜）、长音频自动按静音切段拼接，以及本地去色噪 + RealESRGAN_x2plus 1080p 超分流水线。
---

# MiniMax H3 1080p 数字人流水线（minimax-h3-digital-human）

本 Skill 固化了一套在 **Google Colab L4（24GB）/ A100（40GB）** 与 **AutoDL / 本地 RTX 5090** 上实测跑通的端到端数字人生产流程：
**本机预检 → 素材准备（2.5s 精华参考视频 + 正脸照 + 32kHz 干声）→ 云端 MiniMax H3 生成 `768×1344` 底片 → 抽帧质检 + 无损原声回贴 → 本地时域去花斑 + `RealESRGAN_x2plus` 超采样 `1080×1920`**。

> **路径约定**：下文中的 `<SKILL_DIR>` 指本 `SKILL.md` 所在的绝对目录路径。执行任意脚本前，请先定位 `<SKILL_DIR>`，不要假设当前工作目录。

---

## 一、实测核心铁律（默认必守）

1. **本人出镜必带 `<Video 1>`（2.5 秒说话参考视频）+ `<Picture 1>`（正面半身照）**：
   - 关掉首帧锁定去换场景时，只传静态照片极易五官漂移；加上 2.5 秒本人说话视频后，动态骨相、唇齿和眼神习惯立刻锁回本人。
2. **参考视频统一精简为 `2.5 秒 / 60 帧 / 24fps / 576px 宽 / 无音轨`**：
   - 收到任意长视频时，**不要直接传给 H3**。先用 `<SKILL_DIR>/scripts/trim_ref_video.py` 自动扫描最清晰、正面稳定说话的 2.5 秒片段并裁剪。
   - Colab L4 实测：相比 5~6 秒参考视频，**`576×1024` 提速 40.3%（7.5→4.5 分钟），`768×1344` 提速 44.8%（15.0→8.3 分钟）**，相似度零损失。
3. **标准出片分辨率档位**：
   - **测试提示词 / 快速抽卡**：`576×1024`（L4 约 4.5 分钟/6.5s）
   - **正式发片推荐档（终极 1080p 流水线）**：云端原生 `768×1344`（L4 约 8.3 分钟/6.5s；A100-40GB 约 6.4 分钟/10.2s）→ 运行 `<SKILL_DIR>/scripts/upscale_clean_1080p.py` 做 **轻度时域去花斑（`hqdn3d`）+ `RealESRGAN_x2plus`（95% 混合）超采样 `1080×1920`**。
   - **禁止让 H3 4 步 Turbo 原生直出 `1088×1920`**（超出 H3 768p 训练分布，极易整片坍塌为全屏灰噪点）。
4. **固定机位自动首尾双锁帧（防缓慢推近发散）**：
   - `--mode desk` 已默认串联两个 `MiniMaxH3AddGuide`（`frame_idx=0` 首帧 + `frame_idx=-1` 尾帧锁死同一张正脸照），彻底杜绝 10 秒口播后半段自动推镜。
5. **Colab 选 A100 必关 `High-RAM`**：
   - 使用 Google AI Ultra / Colab Pro+ 切 `A100 GPU` 时，**务必关闭 `High-RAM` 开关**。标准 A100 已自带 `83.5 GB` 系统内存，关掉可秒连；勾选反而容易撞缺货子池报 HTTP 400 `AssignFailure [4]`。
6. **帧数硬约束 & 无损原声回贴**：
   - H3 固定 `24fps`，总帧数必须满足 **`17k + 5`**（5s=124 帧、6.5s=158 帧、10s=243 帧、上限 15s=362 帧），脚本会自动对齐。
   - 配音对口型模式（`desk` / `teleport`）默认用 `ffmpeg` 把原始无损配音贴回生成视频，彻底去掉音频 VAE 的电子味。
   - 超过 14 秒的长配音，务必开启 `--auto-split` 自动按句末静音切段生成并无缝拼接，不硬塞超过 15 秒。
7. **提示词防翻车**：
   - 禁写「近距离自拍」「双手做丰富手势」「一步一步讲解」；
   - 需要原生双人对话且不想出内嵌字幕时，**中文台词不加双引号**，并在句末写明「画面绝对干净，不加任何字幕和文字」。
   - 完整提示词模板见 [references/prompt-templates.md](references/prompt-templates.md)。

---

## 二、零基础空白环境执行流程（Step-by-Step）

### Step 0：本机依赖预检 + 确认用户素材与云端地址

1. **先跑 3 秒预检脚本**，确认本机已装 `ffmpeg` 及所需 Python 包：
   ```bash
   python3 <SKILL_DIR>/scripts/check_env.py
   ```
   若提示缺少依赖，直接按脚本给出的安装命令（`brew install ffmpeg` / `pip3 install -r <SKILL_DIR>/requirements.txt`）协助用户补齐；若用户只做 `generate_h3.py`（不裁视频也不做本地超分），仅需 `python3` + `ffmpeg` + `curl`。

2. **向用户确认以下 4 项输入**（若用户未提供，先简短问齐，不要臆造路径）：
   - **正面半身照**（`jpg/png`）
   - **本人说话视频**（任意长度原视频，或已裁好的 2.5 秒无音轨参考视频）
   - **干声配音音频**（`mp3/wav`，无 BGM；若跑 `broll` 模式则不需要）
   - **云端 ComfyUI 地址**（Colab Cell 4 输出的 `https://xxx.trycloudflare.com` 或本地/AutoDL `http://127.0.0.1:8188`）

3. **若用户尚未启动云端后端**：
   - 指引用户打开 Google Colab（需 Google AI Ultra / Colab Pro+ 账号切 L4 或 A100，**选 A100 务必关掉 High-RAM**），上传 `<SKILL_DIR>/assets/MiniMax_H3_Colab_Digital_Human.ipynb` 并按顺序运行 **Cell 1 → Cell 4**，把 Cell 4 打印出的 `https://xxx.trycloudflare.com` 公网地址发给你。
   - 拿到地址后先测连通性：
     ```bash
     curl -sS -m 5 "<BASE_URL>/system_stats" | python3 -m json.tool | head -n 20
     ```

### Step 1：把长参考视频自动精简为 2.5 秒标准素材

如果用户发来一段较长的本人说话视频（例如 5 秒、30 秒或更长），先用脚本自动扫描打分并裁剪为 `2.5s / 60 帧 / 24fps / 576px / 无音轨`：

```bash
# 快速自动挑选最高分 2.5 秒窗口并导出
python3 <SKILL_DIR>/scripts/trim_ref_video.py \
  --input "<原视频路径>" \
  --output "<工作目录>/ref_2.5s.mp4" \
  --auto
```
（如需人工复核候选时间段，可先加 `--scan-only` 输出 Top 3 得分时间码与帧带图，再用 `--start <秒> --duration 2.5 --width 576` 精确导出。）

### Step 2：选择模式并提交云端 MiniMax H3 生成

| 模式 (`--mode`) | 适用场景 | 必需输入 | 锁帧策略 | 音频处理 | L4 耗时参考（6.5s） |
|---|---|---|---|---|---|
| **`desk`**（默认最稳） | 原场景固定机位口播 | 照片 + 2.5s 视频 + 配音 | 首尾双锁帧（防推镜） | 无损回贴原声 | `576p` ~4.5m / **`768p` ~8.3m** |
| **`teleport`** | 咖啡馆/高空窗/换装运镜口播 | 照片 + 2.5s 视频 + 配音 | 关闭（释放场景） | 无损回贴原声 | `576p` ~4.5m / **`768p` ~8.3m** |
| **`dialogue`** | 双人会议室小剧场钩子 | 照片 + 2.5s 视频 + 音色音频 | 关闭 | 保留原生双人对话与环境音 | `576p` ~4.5m |
| **`broll`** | 纯文生电影感转场空镜 | 仅提示词（零素材） | 无 | 保留原生立体声环境音 | `576p` **~1.7m** |

执行生成（长音频追加 `--auto-split --max-seg-sec 10.0`）：

```bash
python3 <SKILL_DIR>/scripts/generate_h3.py \
  --base-url "<COMFY_URL>" \
  --mode desk \
  --resolution 768x1344 \
  --portrait "<正脸照路径>" \
  --ref-video "<工作目录>/ref_2.5s.mp4" \
  --audio "<配音路径>" \
  --auto-split --max-seg-sec 10.0 \
  --prompt "<提示词，参考 references/prompt-templates.md>" \
  --out-dir "<输出目录>" \
  --name "<成片前缀>"
```

**出片后必须抽帧自检**：脚本自动在 `<输出目录>/frames_<name>/` 输出关键帧 `f_*.jpg`，请先查看确认人脸相似度、嘴型变化、无多余手指、无意外内嵌字幕；若抽卡翻车，换 `--seed` 重跑该段。

### Step 3：本地去花斑 + 超分 `1080×1920`（正式发片默认开启）

对通过质检的 `768×1344` 底片执行去花斑超分（首次运行自动下载约 64MB 的 `RealESRGAN_x2plus.pth` 缓存至 `~/.cache/upscalers/`）：

```bash
python3 <SKILL_DIR>/scripts/upscale_clean_1080p.py \
  --input "<输出目录>/<name>_final.mp4" \
  --output "<输出目录>/<name>_1080p_clean.mp4" \
  --audio "<对应原始音频路径>"
```

### Step 4：1 分钟短视频省时剪辑建议

不要 60 秒全程大头口播：采用 **30 秒本人出镜（钩子 + 核心论点 + 收口，768p→1080p）+ 30 秒穿插画面（`broll` 空镜 / 录屏 / 信息卡）**，Colab L4 总耗时可从 ~150 分钟压到 ~40 分钟，成片节奏更像实拍 Vlog。

---

## 三、云端模型五件套清单（供 AutoDL / 本地显卡迁移）

全部来自 HuggingFace `Comfy-Org/MiniMax-H3`（总计约 42GB）：
- `diffusion_models`: `minimax_h3_ref2va_pruned_int8_convrot.safetensors`（20.97 GB）
- `loras`: `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors`（1.96 GB）
- `text_encoders`: `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`（15.69 GB）
- `video_vae`: `minimax_h3_video_vae_int8_convrot.safetensors`（2.81 GB）
- `audio_vae`: `minimax_h3_audio_vae_fp32.safetensors`（0.61 GB）

---

## 四、交付给用户前验收清单

- [ ] 本人出镜均已带 `2.5s / 60 帧` 精简参考视频；
- [ ] 已查看 `frames_<name>/f_*.jpg` 关键帧，人脸一致、嘴型自然、无多余手指、无意外字幕；
- [ ] 口播类成片已无损回贴原始干声，音画同步无电子味；
- [ ] 正式发片已过 `upscale_clean_1080p.py`，输出 `1080×1920` 清晰无面部花斑。
