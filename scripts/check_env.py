#!/usr/bin/env python3
"""Preflight environment checker for minimax-h3-digital-human skill.

Checks required CLI tools and Python packages so a blank-context user
immediately sees what is ready and gets exact one-line install commands for anything missing.
"""
import importlib
import shutil
import sys


def check_cmd(name: str) -> bool:
    return shutil.which(name) is not None


def check_pkg(mod: str) -> bool:
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False


def main() -> int:
    print("=== MiniMax H3 Skill 环境预检 ===\n")
    print(f"Python: {sys.version.split()[0]}")

    cli_items = [
        ("ffmpeg", "必需（音视频转码、原声回贴、拼接、去花斑）"),
        ("ffprobe", "必需（读取音频/视频时长与帧率）"),
        ("curl", "必需（断点续传下载云端成片）"),
    ]
    missing_cli = []
    for cmd, desc in cli_items:
        ok = check_cmd(cmd)
        print(f"  [{'OK' if ok else 'MISSING'}] {cmd:<10} - {desc}")
        if not ok:
            missing_cli.append(cmd)

    py_items = [
        ("cv2", "opencv-python", "trim_ref_video.py + upscale_clean_1080p.py"),
        ("numpy", "numpy", "trim_ref_video.py + upscale_clean_1080p.py"),
        ("torch", "torch", "upscale_clean_1080p.py（1080p 超分）"),
        ("spandrel", "spandrel", "upscale_clean_1080p.py（加载 RealESRGAN_x2plus）"),
    ]
    missing_py = []
    for mod, pip_name, desc in py_items:
        ok = check_pkg(mod)
        print(f"  [{'OK' if ok else 'MISSING'}] {pip_name:<14} - {desc}")
        if not ok:
            missing_py.append(pip_name)

    if check_pkg("torch"):
        import torch
        if torch.cuda.is_available():
            print(f"\n加速后端: CUDA ({torch.cuda.get_device_name(0)})")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            print("\n加速后端: Apple Silicon MPS（本机免费硬件加速）")
        else:
            print("\n加速后端: CPU（超分速度较慢，建议在 Apple Silicon Mac 或 GPU 机器运行超分）")

    print()
    if not missing_cli and not missing_py:
        print("✅ 全部依赖已就绪！可直接开始运行 trim_ref_video.py / generate_h3.py / upscale_clean_1080p.py。")
        return 0

    print("⚠️ 检测到缺失依赖，请复制运行以下命令补齐：\n")
    if "ffmpeg" in missing_cli or "ffprobe" in missing_cli:
        print("  # macOS (Homebrew):")
        print("  brew install ffmpeg")
        print("  # Windows (winget):")
        print("  winget install Gyan.FFmpeg\n")
    if missing_py:
        print(f"  pip3 install {' '.join(missing_py)}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
