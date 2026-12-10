import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# 单卡推理：只用一个进程，固定在 0 号卡（CPU 环境会自动忽略）
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from cuda_env import ensure_cuda_libs
ensure_cuda_libs()

import ocr_det
import ocr_crop

DEFAULT_INPUT = "/home/ma-user/work/g60107125/process/字幕_data.jsonl"
DEFAULT_OUTPUT = "/home/ma-user/work/g60107125/process/字幕_result.jsonl"


def _parse_args():
    ap = argparse.ArgumentParser(
        description="单进程 OCR 推理 + 裁剪，输出 jsonl 和裁剪后的视频")
    ap.add_argument("--input-jsonl", default=DEFAULT_INPUT)
    ap.add_argument("--output-jsonl", default=DEFAULT_OUTPUT)
    ap.add_argument("--cropped-dir", default=ocr_crop.CROPPED_DIR)
    ap.add_argument("--fps", type=float, default=ocr_det.FPS)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--raw-json", default="",
                    help="可选：额外保存完整原始推理结果的 JSON 文件")
    ap.add_argument("--no-save-cropped", action="store_true",
                    help="只推理并写 jsonl，不保存裁剪视频")
    return ap.parse_args()


def _crop_video(video_path, result, cropped_dir):
    """根据推理结果规划并保存裁剪视频，返回裁剪信息。"""
    plan = {"top": 0, "bottom": 0, "left": 0, "right": 0, "rects": []}
    if result.get("frames"):
        plan = ocr_crop.plan_crop(
            [f.get("results") or [] for f in result["frames"]],
            (result["height"], result["width"]))

    out_path = os.path.join(cropped_dir, os.path.basename(video_path))
    info = {"crop_plan": plan}
    if any(plan.get(k, 0) for k in ("top", "bottom", "left", "right")):
        ok = ocr_crop.save_cropped_video(video_path, plan, out_path)
    else:
        os.makedirs(cropped_dir, exist_ok=True)
        shutil.copy2(video_path, out_path)
        info["copied_original"] = True
        ok = True
    info["cropped_video"] = out_path if ok else None
    return info


def main():
    args = _parse_args()
    with open(args.input_jsonl, "r", encoding="utf-8") as fr:
        items = [json.loads(line) for line in fr if line.strip()]

    raw_all = []
    with open(args.output_jsonl, "w", encoding="utf-8") as fw:
        for i, item in enumerate(items, 1):
            video_path = item["video_fn"]
            try:
                result = ocr_det.process_video(
                    video_path, fps=args.fps, batch_size=args.batch_size)
            except Exception as e:
                result = {"video_fn": video_path, "error": str(e)}

            raw = result.pop("_raw_results", None)
            if raw is not None and args.raw_json:
                raw_all.append({
                    "video_fn": video_path,
                    "fps": result.get("fps"),
                    "video_fps": result.get("video_fps"),
                    "width": result.get("width"),
                    "height": result.get("height"),
                    "num_frames": result.get("num_frames"),
                    "frames": raw,
                })

            if not result.get("error") and not args.no_save_cropped:
                try:
                    result.update(_crop_video(video_path, result,
                                              args.cropped_dir))
                except Exception as e:
                    result["crop_error"] = str(e)

            fw.write(json.dumps(result, ensure_ascii=False) + "\n")
            fw.flush()

            plan = result.get("crop_plan") or {}
            print(f"[{i}/{len(items)}] {os.path.basename(video_path)} "
                  f"plan={ {k: plan.get(k, 0) for k in ('top', 'bottom', 'left', 'right')} } "
                  f"cropped={bool(result.get('cropped_video'))}", flush=True)

    if args.raw_json:
        with open(args.raw_json, "w", encoding="utf-8") as f:
            json.dump(raw_all, f, ensure_ascii=False)
        print(f"raw results saved to {args.raw_json}")


if __name__ == "__main__":
    main()
