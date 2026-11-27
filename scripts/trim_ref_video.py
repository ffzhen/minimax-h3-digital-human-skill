#!/usr/bin/env python3
"""Smartly trim any long talking video into a compact 2.5s (60-frame, 24fps, 576px, silent) MiniMax H3 reference clip.

Usage:
  # 1) Scan a long video, score candidate 2.5s windows (sharpness + stability + frontal face + speech), and save contact sheet
  python3 trim_ref_video.py --input long_video.mov --output ref_2.5s.mp4 --scan-only

  # 2) Auto-pick the highest-scoring 2.5s window and export directly
  python3 trim_ref_video.py --input long_video.mov --output ref_2.5s.mp4 --auto

  # 3) Export from a manually verified start timestamp (seconds)
  python3 trim_ref_video.py --input long_video.mov --output ref_2.5s.mp4 --start 3.0 --duration 2.5 --width 576
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np


def probe_video(path: str) -> dict:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate",
            "-of", "json", path,
        ],
        text=True,
    )
    info = json.loads(out)
    dur = float(info["format"]["duration"])
    vstream = next(s for s in info["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    return {
        "duration": dur,
        "width": int(vstream["width"]),
        "height": int(vstream["height"]),
        "has_audio": has_audio,
    }


def extract_audio_rms(path: str, total_sec: float, step: float = 0.5) -> np.ndarray:
    """Return normalized per-step RMS audio energy (0..1) so we prefer active speaking moments over silence."""
    n_bins = max(1, int(np.ceil(total_sec / step)))
    try:
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
            stderr=subprocess.DEVNULL,
        )
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        bin_len = int(8000 * step)
        rms = np.zeros(n_bins, dtype=np.float32)
        for i in range(n_bins):
            seg = samples[i * bin_len : (i + 1) * bin_len]
            if len(seg) > 0:
                rms[i] = float(np.sqrt(np.mean(seg ** 2)))
        m = rms.max()
        return rms / m if m > 1e-6 else rms
    except Exception:
        return np.ones(n_bins, dtype=np.float32) * 0.5


def scan_candidates(path: str, target_dur: float = 2.5, scan_dir: str = None) -> list:
    meta = probe_video(path)
    total_dur = meta["duration"]
    if total_dur <= target_dur + 0.1:
        return [{"start": 0.0, "end": total_dur, "score": 1.0, "note": "video already short"}]

    step = 0.5
    audio_rms = extract_audio_rms(path, total_dur, step=step) if meta["has_audio"] else None

    # Load OpenCV Haar face detector if bundled (graceful fallback if absent)
    face_cascade = None
    try:
        haar_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(haar_path):
            face_cascade = cv2.CascadeClassifier(haar_path)
    except Exception:
        pass

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sample_times = np.arange(0.0, max(0.1, total_dur - 0.05), step)

    sharpness_list = []
    face_list = []
    motion_list = []
    prev_gray = None

    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, frame = cap.read()
        if not ok:
            sharpness_list.append(0.0)
            face_list.append(0.0)
            motion_list.append(1.0)
            continue
        h, w = frame.shape[:2]
        scale = 320.0 / max(1, min(h, w))
        small = cv2.resize(frame, (int(w * scale), int(h * scale)))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # 1. Sharpness (Laplacian variance)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharpness_list.append(sharp)

        # 2. Frontal face presence + size bonus
        face_score = 0.5
        if face_cascade is not None:
            faces = face_cascade.detectMultiScale(gray, 1.15, 4, minSize=(40, 40))
            if len(faces) > 0:
                best_area = max(fw * fh for (_, _, fw, fh) in faces)
                face_score = min(1.0, 0.7 + (best_area / (gray.shape[0] * gray.shape[1])) * 1.5)
            else:
                face_score = 0.2
        face_list.append(face_score)

        # 3. Camera stability (moderate motion is natural talking; huge jump = cut/shake)
        if prev_gray is not None and prev_gray.shape == gray.shape:
            diff = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)))) / 255.0
            motion_list.append(diff)
        else:
            motion_list.append(0.02)
        prev_gray = gray

    cap.release()

    sharp_arr = np.array(sharpness_list, dtype=np.float32)
    sharp_norm = sharp_arr / (np.percentile(sharp_arr, 95) + 1e-6)
    sharp_norm = np.clip(sharp_norm, 0.0, 1.0)
    face_arr = np.array(face_list, dtype=np.float32)
    motion_arr = np.array(motion_list, dtype=np.float32)
    # Ideal talking motion diff is ~0.01..0.06; penalize huge camera shake (>0.12) or dead freeze (<0.003)
    stab_arr = np.clip(1.0 - np.maximum(0.0, motion_arr - 0.06) * 8.0, 0.0, 1.0)
    stab_arr = np.where(motion_arr < 0.002, stab_arr * 0.5, stab_arr)

    win_bins = max(1, int(round(target_dur / step)))
    candidates = []
    # Avoid very first 0.5s if video >= 6s (often camera-press wobble)
    start_idx_min = 1 if total_dur >= 6.0 else 0
    for i in range(start_idx_min, max(start_idx_min + 1, len(sample_times) - win_bins + 1)):
        sl = slice(i, i + win_bins)
        s_sharp = float(np.mean(sharp_norm[sl]))
        s_face = float(np.mean(face_arr[sl]))
        s_stab = float(np.mean(stab_arr[sl]))
        s_audio = float(np.mean(audio_rms[sl])) if audio_rms is not None and i + win_bins <= len(audio_rms) else 0.5
        # Prefer steady framing + frontal face + sharp focus + active speech
        score = 0.35 * s_face + 0.30 * s_sharp + 0.20 * s_stab + 0.15 * s_audio
        candidates.append({
            "start": round(float(sample_times[i]), 2),
            "end": round(float(sample_times[i] + target_dur), 2),
            "score": round(score, 4),
            "sharpness": round(s_sharp, 3),
            "face": round(s_face, 3),
            "stability": round(s_stab, 3),
            "speech": round(s_audio, 3),
        })

    # Non-maximum suppression: pick top 3 non-overlapping windows
    candidates.sort(key=lambda x: x["score"], reverse=True)
    picked = []
    for c in candidates:
        if all(abs(c["start"] - p["start"]) >= target_dur * 0.8 for p in picked):
            picked.append(c)
        if len(picked) >= 3:
            break

    # Optional visual contact sheet for human/agent verification
    if scan_dir:
        os.makedirs(scan_dir, exist_ok=True)
        # Extract up to 12 evenly spaced preview frames with timestamps
        n_frames = min(12, max(4, int(round(total_dur))))
        fps_sample = n_frames / max(1.0, total_dur)
        contact_path = os.path.join(scan_dir, "scan_contact.jpg")
        cols = 4
        rows = int(np.ceil(n_frames / cols))
        vf = (
            f"fps={fps_sample:.4f},scale=270:-2,"
            "drawtext=text='%{pts\\:hms}':x=8:y=8:fontsize=20:fontcolor=yellow:box=1:boxcolor=black@0.65,"
            f"tile={cols}x{rows}"
        )
        res = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", path, "-frames:v", "1", "-vf", vf, contact_path],
            capture_output=True,
        )
        if res.returncode != 0:
            # Fallback without drawtext if libfreetype is missing
            vf_plain = f"fps={fps_sample:.4f},scale=270:-2,tile={cols}x{rows}"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", path, "-frames:v", "1", "-vf", vf_plain, contact_path],
                check=False,
            )
        if os.path.exists(contact_path):
            for p in picked:
                p["contact_sheet"] = contact_path
    return picked


def export_ref_video(in_path: str, out_path: str, start_sec: float, duration: float, width: int, fps: int = 24):
    meta = probe_video(in_path)
    orig_w, orig_h = meta["width"], meta["height"]
    # Keep portrait 9:16 (576x1024) or landscape 16:9 (1024x576) or proportional even height
    if orig_h > orig_w:
        target_w = width
        target_h = int(round(width * 16 / 9 / 2) * 2)
        vf = f"fps={fps},scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2"
    else:
        target_w = int(round(width * 16 / 9 / 2) * 2) if width <= 640 else width
        target_h = width if width <= 640 else int(round(width * 9 / 16 / 2) * 2)
        vf = f"fps={fps},scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2"

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start_sec:.3f}",
            "-t", f"{duration:.3f}",
            "-i", in_path,
            "-vf", vf,
            "-an",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            out_path,
        ],
        check=True,
    )
    out_meta = probe_video(out_path)
    frames = int(round(out_meta["duration"] * fps))
    return {
        "output": os.path.abspath(out_path),
        "start": start_sec,
        "duration": round(out_meta["duration"], 3),
        "width": out_meta["width"],
        "height": out_meta["height"],
        "fps": fps,
        "approx_frames": frames,
        "size_kb": round(os.path.getsize(out_path) / 1024, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Trim a long talking video into a 2.5s (60-frame, 576px) MiniMax H3 reference clip.")
    ap.add_argument("--input", required=True, help="Source talking video (.mov/.mp4)")
    ap.add_argument("--output", required=True, help="Output compact reference video (.mp4)")
    ap.add_argument("--duration", type=float, default=2.5, help="Reference duration in seconds (default 2.5s = 60 frames @ 24fps)")
    ap.add_argument("--width", type=int, default=576, help="Short-edge width for portrait (default 576 -> 576x1024)")
    ap.add_argument("--start", type=float, default=None, help="Manual start timestamp in seconds")
    ap.add_argument("--auto", action="store_true", help="Automatically select highest-scoring 2.5s window and export")
    ap.add_argument("--scan-only", action="store_true", help="Only scan candidates and output contact sheet + JSON recommendations")
    args = ap.parse_args()

    if not os.path.exists(args.input):
        sys.exit(f"Input not found: {args.input}")

    scan_dir = os.path.dirname(os.path.abspath(args.output))

    if args.scan_only or (args.start is None and not args.auto):
        picks = scan_candidates(args.input, target_dur=args.duration, scan_dir=scan_dir)
        print(json.dumps({"mode": "scan", "input": args.input, "recommendations": picks}, ensure_ascii=False, indent=2))
        return

    if args.start is None:
        picks = scan_candidates(args.input, target_dur=args.duration, scan_dir=scan_dir)
        start_sec = picks[0]["start"]
        print(f"Auto-selected best {args.duration}s window: {start_sec}s -> {start_sec + args.duration}s (score={picks[0]['score']})", flush=True)
    else:
        start_sec = args.start

    res = export_ref_video(args.input, args.output, start_sec, args.duration, args.width)
    print(json.dumps({"mode": "exported", **res}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
