import argparse
import json
import os

import decord
from PIL import Image

from remove_icon_video import CORNERS, get_logos, parse_description


def parse_args():
    parser = argparse.ArgumentParser(description="Crop TV logos according to result jsonl")
    parser.add_argument(
        "--result_jsonl",
        type=str,
        default="/home/ma-user/work/g60107125/new_project/icon_det/台标_data_test_result.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/ma-user/work/g60107125/new_project/icon_det/台标_crops",
    )
    return parser.parse_args()


def crop_box(width, height, ratio, position):
    logo_w = ratio * width
    margin = max(10, int(round(logo_w * 0.6)))
    crop_w = min(width, int(round(logo_w + 2 * margin)))
    crop_h = min(height, max(int(round(3 * logo_w)), int(round(0.15 * height))))

    if position == "top_left":
        return 0, 0, crop_w, crop_h
    if position == "top_right":
        return width - crop_w, 0, width, crop_h
    if position == "bottom_left":
        return 0, height - crop_h, crop_w, height
    if position == "bottom_right":
        return width - crop_w, height - crop_h, width, height
    return None


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    manifest_path = os.path.join(args.output_dir, "manifest.jsonl")

    total = 0
    saved = 0
    skipped = 0

    with open(args.result_jsonl, "r", encoding="utf-8") as fr, open(
        manifest_path, "w", encoding="utf-8"
    ) as fm:
        for line in fr:
            line = line.strip()
            if not line:
                continue
            total += 1
            rec = json.loads(line)
            video_fn = rec["video_fn"]
            frame_idx = rec.get("frame_idx")
            desc = parse_description(rec.get("description"))

            if desc is None or frame_idx is None:
                skipped += 1
                continue

            logos = get_logos(desc)
            valid_logos = [
                logo
                for logo in logos
                if logo.get("position") in CORNERS
                and float(logo.get("horizontal_ratio", 0)) > 0
            ]
            if not valid_logos:
                skipped += 1
                continue

            try:
                vr = decord.VideoReader(video_fn)
                frame_idx = min(int(frame_idx), len(vr) - 1)
                frame = vr.get_batch([frame_idx]).asnumpy()[0]
                img = Image.fromarray(frame).convert("RGB")
            except Exception as e:
                print("read failed:", video_fn, e)
                skipped += 1
                continue

            video_name = os.path.splitext(os.path.basename(video_fn))[0]
            for logo_index, logo in enumerate(valid_logos):
                ratio = float(logo.get("horizontal_ratio", 0))
                position = logo.get("position")
                box = crop_box(img.width, img.height, ratio, position)
                if box is None:
                    continue

                suffix = "_logo%d" % logo_index if len(valid_logos) > 1 else ""
                out_name = "%s_f%d%s.jpg" % (video_name, frame_idx, suffix)
                out_path = os.path.join(args.output_dir, out_name)
                img.crop(box).save(out_path, quality=95)

                fm.write(
                    json.dumps(
                        {
                            "video_fn": video_fn,
                            "frame_idx": frame_idx,
                            "logo_index": logo_index,
                            "position": position,
                            "horizontal_ratio": ratio,
                            "crop_box": list(box),
                            "crop_path": out_path,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                saved += 1

    print("total=%d saved=%d skipped=%d output=%s" % (total, saved, skipped, args.output_dir))


if __name__ == "__main__":
    main()
