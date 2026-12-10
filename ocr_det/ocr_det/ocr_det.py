import argparse
import cv2
import os
import json
import numpy as np
from tqdm import tqdm

# 必须在 import paddle 之前设置；run.py 会按进程覆盖为对应的卡号
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = '1'

from cuda_env import ensure_cuda_libs
ensure_cuda_libs()

import paddle
from paddleocr import PaddleOCR


def _select_device():
    """优先使用 GPU；没有 GPU 版 paddle 时自动回退 CPU。"""
    want = os.environ.get("OCR_DEVICE", "gpu:0")
    try:
        has_cuda = paddle.device.is_compiled_with_cuda()
        gpu_num = paddle.device.cuda.device_count() if has_cuda else 0
    except Exception:
        has_cuda, gpu_num = False, 0

    if want.lower() != "cpu" and has_cuda and gpu_num > 0:
        paddle.set_device("gpu:0")  # CUDA_VISIBLE_DEVICES 已限定可见卡
        name = ""
        try:
            name = f" ({paddle.device.cuda.get_device_name(0)})"
        except Exception:
            pass
        print(f"[OCR] using GPU: gpu:0{name}", flush=True)
    else:
        paddle.set_device("cpu")
        if want.lower() != "cpu":
            print("[OCR] CUDA unavailable: installed paddlepaddle is CPU-only "
                  "(need paddlepaddle-gpu 3.x). Falling back to CPU.", flush=True)
        else:
            print("[OCR] using CPU (OCR_DEVICE=cpu)", flush=True)


_select_device()

INPUT_JSONL = "/home/ma-user/work/g60107125/process/字幕_data.jsonl"
OUTPUT_JSONL = "/home/ma-user/work/g60107125/process/字幕_ocr_det.jsonl"
OUTPUT_JSON = "/home/ma-user/work/g60107125/process/字幕_ocr_det_all.json"
FPS = 8.0
BATCH_SIZE = 64
# 检测阶段把长边限制在 640 内，CPU 推理明显加速，坐标仍映射回原图；
# 需要更高精度可设环境变量 OCR_DET_LIMIT_SIDE_LEN=960 重跑
DET_LIMIT_SIDE_LEN = int(os.environ.get("OCR_DET_LIMIT_SIDE_LEN", "640"))
DET_LIMIT_TYPE = os.environ.get("OCR_DET_LIMIT_TYPE", "max")

ocr = PaddleOCR(
    use_textline_orientation=False,
    lang="ch",
    text_detection_model_name="PP-OCRv5_server_det",
    text_detection_model_dir='/cache/PaddleOCR/PP-OCRv5_server_det_infer',
    text_recognition_model_name="PP-OCRv5_server_rec",
    text_recognition_model_dir='/cache/PaddleOCR/PP-OCRv5_server_rec_infer',
    text_det_limit_side_len=DET_LIMIT_SIDE_LEN,
    text_det_limit_type=DET_LIMIT_TYPE,
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
)


def extract_frames(video_path, fps=FPS):
    """按指定帧率抽帧，返回 (frame_index, frame) 列表及视频原始帧率。

    用 grab() 逐帧跳过、仅在目标帧 retrieve() 解码，避免对跳过的帧做
    颜色转换/解码开销；并按 CAP_PROP_POS_FRAMES 精确定位目标帧。
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], 0.0

    try:
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if video_fps <= 0:
            return [], 0.0

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(int(round(video_fps / fps)), 1)

        frames = []
        idx = 0
        while total <= 0 or idx < total:
            if not cap.grab():
                break
            if idx % step == 0:
                ret, frame = cap.retrieve()
                if ret:
                    frames.append((idx, frame))
            idx += 1
        return frames, video_fps
    finally:
        cap.release()


def detect_batch(frames):
    """对一批帧做 OCR，返回每帧的识别结果及原始推理结果。"""
    if not frames:
        return [], []
    imgs = [f for _, f in frames]
    results = ocr.predict(imgs)
    det_per_frame = []
    raw_per_frame = []
    for res in results:
        raw_per_frame.append(res.json)
        texts = list(res.get('rec_texts') or [])
        scores = list(res.get('rec_scores') or [])
        polys = res.get('rec_polys')
        if polys is None:
            polys = res.get('dt_polys')
        polys = list(polys) if polys is not None else []
        items = []
        for i, text in enumerate(texts):
            box = np.asarray(polys[i]).tolist() if i < len(polys) else None
            score = float(scores[i]) if i < len(scores) else None
            items.append({"text": text, "score": score, "box": box})
        det_per_frame.append(items)
    return det_per_frame, raw_per_frame


def process_video(video_path, fps=FPS, batch_size=BATCH_SIZE):
    """只做推理，不做任何裁剪规划。"""
    frames, video_fps = extract_frames(video_path, fps)
    det_per_frame = []
    raw_per_frame = []
    for i in range(0, len(frames), batch_size):
        dets, raws = detect_batch(frames[i:i + batch_size])
        det_per_frame.extend(dets)
        raw_per_frame.extend(raws)

    height, width = frames[0][1].shape[:2] if frames else (0, 0)
    return {
        "video_fn": video_path,
        "fps": fps,
        "video_fps": video_fps,
        "width": width,
        "height": height,
        "num_frames": len(frames),
        "frames": [
            {
                "frame_idx": frame_idx,
                "time": round(frame_idx / video_fps, 3) if video_fps else None,
                "results": boxes,
            }
            for (frame_idx, _), boxes in zip(frames, det_per_frame)
        ],
        "_raw_results": [
            {
                "frame_idx": frame_idx,
                "time": round(frame_idx / video_fps, 3) if video_fps else None,
                "result": raw,
            }
            for (frame_idx, _), raw in zip(frames, raw_per_frame)
        ],
    }


def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-jsonl", default=INPUT_JSONL)
    ap.add_argument("--fps", type=float, default=FPS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--output-jsonl", default=OUTPUT_JSONL)
    ap.add_argument("--output-raw-jsonl", default=OUTPUT_JSON + ".part")
    return ap.parse_args()


def main():
    args = _parse_args()
    with open(args.input_jsonl, 'r', encoding='utf-8') as fr:
        all_items = [json.loads(line) for line in fr if line.strip()]

    n = len(all_items)
    start = n * args.shard_index // args.num_shards
    end = n * (args.shard_index + 1) // args.num_shards
    items = all_items[start:end]

    with open(args.output_jsonl, 'w', encoding='utf-8') as fw, \
            open(args.output_raw_jsonl, 'w', encoding='utf-8') as fj:
        for item in tqdm(items, desc=f"shard {args.shard_index}/{args.num_shards}"):
            video_path = item["video_fn"]
            try:
                result = process_video(video_path, fps=args.fps,
                                       batch_size=args.batch_size)
            except Exception as e:
                result = {"video_fn": video_path, "error": str(e)}

            raw = result.pop("_raw_results", None)
            raw_record = {"video_fn": video_path}
            if raw is not None:
                for k in ("fps", "video_fps", "width", "height",
                          "num_frames"):
                    raw_record[k] = result.get(k)
                raw_record["frames"] = raw
            else:
                raw_record["error"] = result.get("error")
            fj.write(json.dumps(raw_record, ensure_ascii=False) + "\n")
            fj.flush()

            print(result)
            fw.write(json.dumps(result, ensure_ascii=False) + "\n")
            fw.flush()


if __name__ == "__main__":
    main()
