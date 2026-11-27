#!/usr/bin/env python3
"""Clean 1080p video super-resolution for MiniMax H3 outputs.

Fixes 4-step Turbo + INT8 Video-VAE skin blotchiness / temporal flicker via:
  1) Gentle temporal + chroma denoise (hqdn3d=1.2:1.5:3.0:3.5)
  2) RealESRGAN_x2plus 2x photorealistic super-sampling (via spandrel on MPS/CUDA/CPU)
  3) High-quality INTER_AREA downsample to crisp 1080x1920 (or 1920x1080) with 95% blend
  4) Lossless audio remux + faststart MP4
"""
import argparse
import os
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np
import torch
from spandrel import ModelLoader

MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
MODEL_PATH = os.path.expanduser("~/.cache/upscalers/RealESRGAN_x2plus.pth")


def ensure_model() -> str:
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 10_000_000:
        print("Downloading RealESRGAN_x2plus.pth (~64MB)...", flush=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def upscale_video(
    in_mp4: str,
    out_mp4: str,
    audio_path: str = None,
    target_w: int = None,
    target_h: int = None,
    blend: float = 0.95,
    denoise: bool = True,
    crf: int = 16,
):
    device = pick_device()
    model = ModelLoader().load_from_file(ensure_model()).to(device).eval()

    src_mp4 = in_mp4
    tmp_denoised = None
    if denoise:
        tmp_denoised = out_mp4 + ".denoised.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", in_mp4,
                "-vf", "hqdn3d=1.2:1.5:3.0:3.5",
                "-c:v", "libx264", "-preset", "fast", "-crf", "14", "-an",
                tmp_denoised,
            ],
            check=True,
        )
        src_mp4 = tmp_denoised

    cap = cv2.VideoCapture(src_mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if not target_w or not target_h:
        if in_h >= in_w:
            target_w, target_h = 1080, 1920
        else:
            target_w, target_h = 1920, 1080

    print(f"Upscaling {in_mp4} ({in_w}x{in_h}, {total} frames @ {fps:.2f}fps) -> {target_w}x{target_h} on {device} (blend={blend}, denoise={denoise})", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    tmp_video = out_mp4 + ".noaudio.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{target_w}x{target_h}", "-r", f"{fps:.6f}",
            "-i", "-",
            "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
            tmp_video,
        ],
        stdin=subprocess.PIPE,
    )

    t0 = time.time()
    idx = 0
    with torch.no_grad():
        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
            sr = model(tensor).clamp(0, 1)
            sr_rgb = (sr.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            sr_bgr = cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2BGR)

            interp = cv2.INTER_AREA if sr_bgr.shape[1] > target_w else cv2.INTER_LANCZOS4
            sr_out = cv2.resize(sr_bgr, (target_w, target_h), interpolation=interp)
            if blend < 1.0:
                base_out = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                final_frame = cv2.addWeighted(sr_out, blend, base_out, 1.0 - blend, 0)
            else:
                final_frame = sr_out

            proc.stdin.write(final_frame.tobytes())
            idx += 1
            if idx % 30 == 0 or idx == total:
                print(f"  Frame {idx}/{total} ({time.time() - t0:.1f}s)", flush=True)

    cap.release()
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg encode failed")

    audio_src = audio_path if audio_path else in_mp4
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", tmp_video,
            "-i", audio_src,
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            "-movflags", "+faststart",
            out_mp4,
        ],
        check=True,
    )
    os.remove(tmp_video)
    if tmp_denoised and os.path.exists(tmp_denoised):
        os.remove(tmp_denoised)
    print(f"Saved clean 1080p video: {out_mp4} ({time.time() - t0:.1f}s total)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Temporal denoise + RealESRGAN_x2plus 1080p upscaler for MiniMax H3.")
    ap.add_argument("--input", required=True, help="Input H3 MP4 (768x1344 or 576x1024)")
    ap.add_argument("--output", required=True, help="Output 1080p MP4")
    ap.add_argument("--audio", default=None, help="Optional lossless audio override (wav/mp3); defaults to input video's audio")
    ap.add_argument("--width", type=int, default=None, help="Target width (auto 1080 portrait / 1920 landscape)")
    ap.add_argument("--height", type=int, default=None, help="Target height (auto 1920 portrait / 1080 landscape)")
    ap.add_argument("--blend", type=float, default=0.95, help="RealESRGAN blend ratio (default 0.95)")
    ap.add_argument("--no-denoise", action="store_true", help="Disable pre-SR hqdn3d temporal denoise")
    ap.add_argument("--crf", type=int, default=16, help="H.264 CRF quality (default 16)")
    args = ap.parse_args()

    upscale_video(
        args.input,
        args.output,
        audio_path=args.audio,
        target_w=args.width,
        target_h=args.height,
        blend=args.blend,
        denoise=not args.no_denoise,
        crf=args.crf,
    )


if __name__ == "__main__":
    main()
