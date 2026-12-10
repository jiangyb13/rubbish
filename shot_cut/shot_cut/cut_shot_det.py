"""TransNet V2 视频切镜打标脚本（PyTorch 版，帧对齐与官方实现一致）
用法: python transnet_label.py <视频路径或包含视频的目录> [--out result.jsonl]
依赖: pip install -U transnetv2-pytorch ffmpeg-python torch
"""
import argparse, json, subprocess
from pathlib import Path
from tqdm import tqdm
import numpy as np
import torch
import ffmpeg
import cv2
import os
from transnetv2_pytorch import TransNetV2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHTS = Path(__file__).resolve().parent / "models" / "transnetv2-pytorch-weights.pth"

model = TransNetV2()
state_dict = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
model.load_state_dict(state_dict)
model.eval().to(DEVICE)


def get_fps(path):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=r_frame_rate", "-of", "json", str(path)]
    num, den = json.loads(subprocess.check_output(cmd))["streams"][0]["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    return fps if fps > 0 else 30.0


def load_frames(path, w=48, h=27):
    stream, _ = (ffmpeg.input(str(path))
                 .output("pipe:", format="rawvideo", pix_fmt="rgb24", s=f"{w}x{h}")
                 .run(capture_stdout=True, capture_stderr=True))
    return np.frombuffer(stream, np.uint8).reshape(-1, h, w, 3)


def predict(frames, win=100, stride=50):
    """滑窗推理，预测序列与原视频逐帧对齐（与官方实现一致）"""
    n = len(frames)
    # 前面补25帧首帧，后面补足到 stride 的整数倍（末帧重复填充）
    end = 25 + stride - (n % stride if n % stride else stride)
    padded = np.concatenate(
        [np.repeat(frames[:1], 25, 0), frames, np.repeat(frames[-1:], end, 0)], 0)
    preds = []
    with torch.no_grad():
        ptr = 0
        while ptr + win <= len(padded):
            x = torch.from_numpy(padded[ptr:ptr + win]).unsqueeze(0).to(DEVICE)
            logits, _ = model(x)
            preds.append(torch.sigmoid(logits).cpu().numpy()[0, 25:75, 0])
            ptr += stride
    return np.concatenate(preds)[:n]   # 去掉末尾多余的填充帧


def load_color_frames(path, w=160, h=90):
    stream, _ = (ffmpeg.input(str(path))
                 .output("pipe:", format="rawvideo", pix_fmt="rgb24", s=f"{w}x{h}")
                 .run(capture_stdout=True, capture_stderr=True))
    return np.frombuffer(stream, np.uint8).reshape(-1, h, w, 3)


def motion_context(color_frames):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in color_frames]
    eq = [clahe.apply(g) for g in gray]
    small = np.stack([cv2.resize(f, (96, 54), interpolation=cv2.INTER_AREA)
                      for f in color_frames]).astype(np.int32)
    q = small // 32
    bins = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    hists = np.stack([np.bincount(b.ravel(), minlength=512) for b in bins]).astype(np.float32)
    hists /= hists.sum(axis=1, keepdims=True) + 1e-6
    return eq, hists


def boundary_features(eq, hists, i):
    n = len(eq)
    k = 5
    a, b = max(0, i - k + 1), i + 1
    c, e = min(n, i + 1 + k), min(n, i + 1 + 2 * k)
    hb = hists[a:b].mean(0)
    ha = hists[b:c].mean(0)
    hl = hists[c:e].mean(0) if e > c else ha
    da = float(np.abs(ha - hl).sum() / 2)

    if i < 1 or i + 1 >= n:
        return 0.0, 0.0, da
    orb = cv2.ORB_create(600)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    k1, d1 = orb.detectAndCompute(eq[i], None)
    k2, d2 = orb.detectAndCompute(eq[i + 1], None)
    match = 0.0
    if d1 is not None and d2 is not None and len(k1) > 5 and len(k2) > 5:
        matches = bf.knnMatch(d1, d2, k=2)
        good = sum(1 for m in matches if len(m) == 2 and m[0].distance < 0.75 * m[1].distance)
        match = good / min(len(k1), len(k2))
    try:
        _, resp = cv2.phaseCorrelate(np.float32(eq[i]), np.float32(eq[i + 1]))
    except cv2.error:
        resp = 0.0
    return match, float(resp), da


def accept_cut(prob, pc_resp, da):
    if pc_resp <= 0.35:
        return prob > 0.65
    return prob > 0.5 and da > 0.1


def detect_cuts(probs, color_frames, fps, model_thr=0.7, min_gap_sec=0.25):
    n = len(probs)
    cand = [i for i in range(2, n - 2)
            if probs[i] >= model_thr and probs[i] >= probs[i - 1] and probs[i] >= probs[i + 1]]

    min_gap = max(1, int(round(min_gap_sec * fps)))
    keep = []
    for i in sorted(cand, key=lambda j: probs[j], reverse=True):
        if all(abs(i - j) >= min_gap for j in keep):
            keep.append(i)

    if not keep:
        return []
    eq, hists = motion_context(color_frames)
    cuts = []
    for i in keep:
        if i + 1 >= len(eq):
            continue
        _, pc_resp, da = boundary_features(eq, hists, i)
        if accept_cut(float(probs[i]), pc_resp, da):
            cuts.append(i)
    return sorted(cuts)


def probs_to_scenes(probs, threshold=0.5, min_shot_frames=8):
    """与官方 predictions_to_scenes 相同逻辑 + 碎镜头合并"""
    binary = (probs > threshold).astype(np.uint8)
    scenes, start, t_prev = [], 0, 0
    for i, t in enumerate(binary):
        if t_prev == 1 and t == 0:
            start = i
        if t_prev == 0 and t == 1 and i != 0:
            scenes.append([start, i])
        t_prev = t
    if t_prev == 0:
        scenes.append([start, len(binary) - 1])
    if not scenes:
        scenes = [[0, len(binary) - 1]]

    merged = []
    for s in scenes:
        if merged and s[1] - s[0] < min_shot_frames:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return merged


def label_video(path):
    fps = get_fps(path)
    frames = load_frames(path)
    probs = predict(frames)
    color_frames = load_color_frames(path)
    cuts = detect_cuts(probs, color_frames, fps)
    return {
        "video": str(path),
        "is_multi_shot": len(cuts) > 0,
        "shot_count": len(cuts) + 1,
        "cut_count": len(cuts),
        "cut_timestamps": [round(c / fps, 2) for c in cuts],
        "cut_frame_ids": [int(c) for c in cuts],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/ma-user/work/g60107125/script/TransNetV2-master/041b2797-ad32-45e3-a09b-b59c8d3342c8_shot_108.mp4")
    ap.add_argument("--out", default="result.jsonl")
    args = ap.parse_args()


    with open(args.src,'r',encoding='utf-8') as fr:
        with open(args.out, "w", encoding="utf-8") as f:
            for line in tqdm(fr.readlines()):
                item=json.loads(line)
                args.src=item["video_fn"]
                src = Path(args.src)
                videos = [src] if src.is_file() else sorted(
                    p for p in src.rglob("*") if p.suffix.lower() in {".mp4", ".mkv", ".avi", ".mov", ".webm"})

                for v in videos:
                    try:
                        r = label_video(v)
                    except Exception as e:
                        r = {"video": str(v), "error": f"{type(e).__name__}: {e}"}
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    print(json.dumps(r, ensure_ascii=False))