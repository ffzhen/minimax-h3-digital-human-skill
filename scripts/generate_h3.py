#!/usr/bin/env python3
"""Production MiniMax H3 ComfyUI API runner.

Supports:
  - 4 verified modes: desk (locked first frame), teleport (new scene/outfit), dialogue (native 2-person + voice clone), broll (pure T2V)
  - Single short clip (<=15s) OR automatic long-audio silence-based segmentation & concatenation (--auto-split)
  - Automatic upload to ComfyUI, strict type=='output' filtering (prevents LoadVideo input mix-up), 502 retry resilience
  - Lossless original audio remux + automatic QC keyframe extraction
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_MODELS = {
    "diffusion_models": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "loras": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
    "text_encoders": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "video_vae": "minimax_h3_video_vae_int8_convrot.safetensors",
    "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
}


def align_h3_frames(seconds: float) -> int:
    """MiniMax H3 requires 24fps and frame_count = 17k + 5 (max trained = 362 frames ~= 15.08s)."""
    n = max(5, round(seconds * 24))
    while n % 17 != 5:
        n += 1
    return min(n, 362)


def probe_duration(path: str) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path],
        text=True,
    ).strip()
    return float(out)


def convert_audio_32k(src: str, dst: str, start: float = None, duration: float = None):
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-i", src, "-ar", "32000", "-ac", "2", dst]
    subprocess.run(cmd, check=True)


def split_long_audio(audio_path: str, work_dir: str, max_seg_sec: float = 10.0) -> list:
    """Split audio > max_seg_sec cleanly on natural silence pauses; returns list of wav paths."""
    total = probe_duration(audio_path)
    if total <= 14.8:
        wav = os.path.join(work_dir, "seg_00.wav")
        convert_audio_32k(audio_path, wav)
        return [wav]

    res = subprocess.run(
        ["ffmpeg", "-i", audio_path, "-af", "silencedetect=noise=-30dB:d=0.25", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    pauses = []
    starts = [float(m.group(1)) for m in re.finditer(r"silence_start:\s*([0-9.]+)", res.stderr)]
    ends = [float(m.group(1)) for m in re.finditer(r"silence_end:\s*([0-9.]+)", res.stderr)]
    for s, e in zip(starts, ends):
        pauses.append((s + e) / 2.0)

    cuts = [0.0]
    cur = 0.0
    while total - cur > max_seg_sec:
        candidates = [p for p in pauses if cur + 4.5 <= p <= cur + max_seg_sec]
        if candidates:
            nxt = candidates[-1]
        else:
            nxt = min(total, cur + max_seg_sec)
        cuts.append(nxt)
        cur = nxt
    cuts.append(total)

    seg_wavs = []
    for idx in range(len(cuts) - 1):
        s, e = cuts[idx], cuts[idx + 1]
        if e - s < 0.8:
            continue
        wav = os.path.join(work_dir, f"seg_{idx:02d}.wav")
        convert_audio_32k(audio_path, wav, start=s, duration=e - s)
        seg_wavs.append(wav)
    return seg_wavs


def upload_to_comfy(base_url: str, local_path: str) -> str:
    out = subprocess.check_output(
        ["curl", "-sS", "-f", "-X", "POST", f"{base_url.rstrip('/')}/upload/image", "-F", f"image=@{local_path}", "-F", "overwrite=true"],
        text=True,
    )
    return json.loads(out)["name"]


def build_workflow(
    mode: str,
    prompt: str,
    width: int,
    height: int,
    length: int,
    steps: int,
    seed: int,
    prefix: str,
    portrait_name: str = None,
    ref_video_name: str = None,
    audio_name: str = None,
    ref_image_size: str = "match",
) -> dict:
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": DEFAULT_MODELS["diffusion_models"], "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": DEFAULT_MODELS["loras"], "strength_model": 1.0}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": DEFAULT_MODELS["text_encoders"], "type": "minimax", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": DEFAULT_MODELS["video_vae"]}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": DEFAULT_MODELS["audio_vae"]}},
    }

    ref_inputs = {
        "clip": ["3", 0],
        "vae": ["4", 0],
        "audio_vae": ["5", 0],
        "prompt": prompt,
        "width": width,
        "height": height,
        "length": length,
        "ref_image_size": ref_image_size,
    }

    if portrait_name and mode != "broll":
        wf["6"] = {"class_type": "LoadImage", "inputs": {"image": portrait_name}}
        ref_inputs["ref_images.ref_image_0"] = ["6", 0]

    if audio_name and mode in ("desk", "teleport", "dialogue"):
        wf["7"] = {"class_type": "LoadAudio", "inputs": {"audio": audio_name}}

    if mode == "dialogue" and audio_name:
        ref_inputs["ref_audios.ref_audio_0"] = ["7", 0]

    if ref_video_name and mode != "broll":
        wf["8"] = {"class_type": "LoadVideo", "inputs": {"file": ref_video_name}}
        wf["9"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["8", 0]}}
        ref_inputs["ref_videos.ref_video_0"] = ["9", 0]

    wf["10"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": ref_inputs}

    if mode in ("desk", "teleport"):
        guide_inputs = {
            "positive": ["10", 0],
            "latent": ["10", 1],
            "frame_idx": 0,
            "audio_vae": ["5", 0],
            "audio": ["7", 0],
        }
        if mode == "desk" and portrait_name:
            guide_inputs["vae"] = ["4", 0]
            guide_inputs["image"] = ["6", 0]
        wf["11"] = {"class_type": "MiniMaxH3AddGuide", "inputs": guide_inputs}
        cond_ref = ["11", 0]
        # In desk mode, also anchor the final frame (-1) to the exact same portrait
        # so the camera distance, upper-body framing, and background stay dead-locked
        # with zero zoom-in or framing drift across the entire clip.
        if mode == "desk" and portrait_name:
            wf["11b"] = {
                "class_type": "MiniMaxH3AddGuide",
                "inputs": {
                    "positive": ["11", 0],
                    "latent": ["10", 1],
                    "frame_idx": -1,
                    "vae": ["4", 0],
                    "image": ["6", 0],
                },
            }
            cond_ref = ["11b", 0]
    else:
        cond_ref = ["10", 0]

    wf["12"] = {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": cond_ref}}
    wf["13"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}}
    wf["14"] = {"class_type": "BasicScheduler", "inputs": {"model": ["2", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}}
    wf["15"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    wf["16"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {"noise": ["15", 0], "guider": ["12", 0], "sampler": ["13", 0], "sigmas": ["14", 0], "latent_image": ["10", 1]},
    }
    wf["17"] = {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["4", 0]}}
    wf["18"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["16", 0], "vae": ["5", 0]}}
    wf["19"] = {"class_type": "CreateVideo", "inputs": {"images": ["17", 0], "fps": 24.0, "audio": ["18", 0]}}
    wf["20"] = {
        "class_type": "SaveVideo",
        "inputs": {"video": ["19", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"},
    }
    return wf


def submit_and_download(base_url: str, wf: dict, out_raw: str, tag: str) -> float:
    base = base_url.rstrip("/")
    req = urllib.request.Request(
        f"{base}/prompt",
        data=json.dumps({"prompt": wf}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            prompt_id = json.loads(resp.read().decode("utf-8"))["prompt_id"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"[{tag}] ComfyUI rejected workflow ({e.code}): {e.read().decode('utf-8', errors='ignore')}")

    print(f"[{tag}] Submitted prompt_id={prompt_id}", flush=True)
    t0 = time.time()
    while True:
        time.sleep(5)
        try:
            with urllib.request.urlopen(f"{base}/history/{prompt_id}", timeout=15) as r:
                hist = json.loads(r.read().decode("utf-8"))
        except Exception as e:
            print(f"[{tag}] Poll error (retrying): {e}", flush=True)
            continue
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = entry.get("status", {})
            elapsed = time.time() - t0
            if status.get("status_str") == "error":
                raise RuntimeError(f"[{tag}] Generation error after {elapsed:.1f}s: {json.dumps(status, ensure_ascii=False)[:1500]}")
            # CRITICAL: only keep type=='output' so LoadVideo input preview is never picked up
            outputs = [
                item
                for node_out in entry.get("outputs", {}).values()
                for key in ("videos", "images", "gifs")
                for item in node_out.get(key, [])
                if item.get("type", "output") == "output"
            ]
            if not outputs:
                raise RuntimeError(f"[{tag}] No output video found in ComfyUI history")
            item = outputs[0]
            qs = urllib.parse.urlencode({
                "filename": item["filename"],
                "subfolder": item.get("subfolder", ""),
                "type": item.get("type", "output"),
            })
            subprocess.run(
                ["curl", "-fSL", "--retry", "5", "--retry-delay", "2", "-C", "-", f"{base}/view?{qs}", "-o", out_raw],
                check=True,
            )
            print(f"[{tag}] Done in {elapsed:.1f}s -> {out_raw}", flush=True)
            return elapsed
        elapsed = int(time.time() - t0)
        if elapsed % 30 < 5:
            print(f"[{tag}] Rendering... {elapsed}s elapsed", flush=True)


def remux_and_qc(raw_mp4: str, final_mp4: str, audio_wav: str, remux: bool, frame_dir: str):
    if remux and audio_wav:
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-i", raw_mp4, "-i", audio_wav,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            "-movflags", "+faststart",
            final_mp4,
        ], check=True)
    else:
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-i", raw_mp4, "-c", "copy", "-movflags", "+faststart",
            final_mp4,
        ], check=True)

    os.makedirs(frame_dir, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", final_mp4,
        "-vf", "fps=0.6,scale=360:-2",
        os.path.join(frame_dir, "f_%02d.jpg"),
    ], check=True)


def main():
    ap = argparse.ArgumentParser(description="Generate digital human or scene videos via MiniMax H3 ComfyUI API.")
    ap.add_argument("--base-url", required=True, help="ComfyUI server URL (e.g. https://xxx.trycloudflare.com)")
    ap.add_argument("--mode", choices=["desk", "teleport", "dialogue", "broll"], default="desk")
    ap.add_argument("--resolution", default="768x1344", help="WxH, e.g. 768x1344 (production) or 576x1024 (fast test)")
    ap.add_argument("--portrait", default=None, help="Local portrait photo path")
    ap.add_argument("--ref-video", default=None, help="Local 2.5s compact reference video path (recommended for all human modes)")
    ap.add_argument("--audio", default=None, help="Local voiceover audio path (wav/mp3/m4a)")
    ap.add_argument("--duration", type=float, default=None, help="Target seconds for dialogue/broll when no audio length drives duration")
    ap.add_argument("--prompt", required=True, help="Generation prompt")
    ap.add_argument("--steps", type=int, default=4, help="Sampling steps (4 fastest Turbo, 6 sharper)")
    ap.add_argument("--seed", type=int, default=-1, help="-1 for random seed")
    ap.add_argument("--ref-image-size", choices=["match", "max"], default="match")
    ap.add_argument("--auto-split", action="store_true", help="Auto-split long audio (>14.8s) on silence pauses and concat outputs")
    ap.add_argument("--max-seg-sec", type=float, default=10.0, help="Max segment duration for --auto-split")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--name", default="h3_out", help="Output filename prefix")
    args = ap.parse_args()

    width, height = map(int, args.resolution.lower().split("x"))
    os.makedirs(args.out_dir, exist_ok=True)

    # Health check
    with urllib.request.urlopen(f"{args.base_url.rstrip('/')}/system_stats", timeout=10) as r:
        assert r.status == 200, "ComfyUI not reachable"

    portrait_name = upload_to_comfy(args.base_url, args.portrait) if args.portrait and args.mode != "broll" else None
    ref_video_name = upload_to_comfy(args.base_url, args.ref_video) if args.ref_video and args.mode != "broll" else None

    if args.mode in ("desk", "teleport"):
        if not args.audio:
            sys.exit(f"Mode '{args.mode}' requires --audio")
        seg_wavs = split_long_audio(args.audio, args.out_dir, max_seg_sec=args.max_seg_sec) if args.auto_split else [os.path.join(args.out_dir, f"{args.name}_input.wav")]
        if not args.auto_split:
            convert_audio_32k(args.audio, seg_wavs[0])

        part_finals = []
        total_sec = 0.0
        for idx, wav_path in enumerate(seg_wavs):
            dur = probe_duration(wav_path)
            frames = align_h3_frames(dur)
            audio_name = upload_to_comfy(args.base_url, wav_path)
            run_seed = random.randint(1, 2**48 - 1) if args.seed < 0 else (args.seed + idx)
            tag = f"{args.name}_p{idx:02d}" if len(seg_wavs) > 1 else args.name
            wf = build_workflow(
                args.mode, args.prompt, width, height, frames, args.steps, run_seed,
                f"minimax_h3/{tag}", portrait_name, ref_video_name, audio_name, args.ref_image_size,
            )
            raw_mp4 = os.path.join(args.out_dir, f"{tag}_raw.mp4")
            final_mp4 = os.path.join(args.out_dir, f"{tag}_final.mp4")
            elapsed = submit_and_download(args.base_url, wf, raw_mp4, tag)
            total_sec += elapsed
            remux_and_qc(raw_mp4, final_mp4, wav_path, remux=True, frame_dir=os.path.join(args.out_dir, f"frames_{tag}"))
            part_finals.append(final_mp4)

        if len(part_finals) > 1:
            concat_txt = os.path.join(args.out_dir, f"{args.name}_concat.txt")
            with open(concat_txt, "w") as f:
                for p in part_finals:
                    f.write(f"file '{os.path.abspath(p)}'\n")
            merged = os.path.join(args.out_dir, f"{args.name}_final.mp4")
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", concat_txt,
                "-c:v", "libx264", "-crf", "16", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                merged,
            ], check=True)
            final_out = merged
        else:
            final_out = part_finals[0]

        print(json.dumps({"ok": True, "final": os.path.abspath(final_out), "parts": part_finals, "seconds": round(total_sec, 1)}, ensure_ascii=False, indent=2))
    else:
        # dialogue or broll (native H3 stereo audio kept)
        audio_name = None
        if args.mode == "dialogue" and args.audio:
            wav_ref = os.path.join(args.out_dir, f"{args.name}_ref_audio.wav")
            convert_audio_32k(args.audio, wav_ref, start=0.0, duration=min(8.0, probe_duration(args.audio)))
            audio_name = upload_to_comfy(args.base_url, wav_ref)
        target_dur = args.duration if args.duration else (6.5 if args.mode == "dialogue" else 5.17)
        frames = align_h3_frames(target_dur)
        run_seed = random.randint(1, 2**48 - 1) if args.seed < 0 else args.seed
        wf = build_workflow(
            args.mode, args.prompt, width, height, frames, args.steps, run_seed,
            f"minimax_h3/{args.name}", portrait_name, ref_video_name, audio_name, args.ref_image_size,
        )
        raw_mp4 = os.path.join(args.out_dir, f"{args.name}_raw.mp4")
        final_mp4 = os.path.join(args.out_dir, f"{args.name}_final.mp4")
        elapsed = submit_and_download(args.base_url, wf, raw_mp4, args.name)
        remux_and_qc(raw_mp4, final_mp4, None, remux=False, frame_dir=os.path.join(args.out_dir, f"frames_{args.name}"))
        print(json.dumps({"ok": True, "final": os.path.abspath(final_mp4), "seconds": round(elapsed, 1)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
