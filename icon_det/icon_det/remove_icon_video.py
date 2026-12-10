import argparse
import json
import multiprocessing as mp
import os
import re
import shutil

import av

CORNERS = ("top_left", "top_right", "bottom_left", "bottom_right")


def parse_description(text):
    if not text:
        return None
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return None
    return None


def parse_args():
    parser = argparse.ArgumentParser(description="Remove TV logos by cropping sides")
    parser.add_argument(
        "--result_jsonl",
        type=str,
        default="/home/ma-user/work/g60107125/new_project/icon_det/台标_no_cut_data_result.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/cache/output/台标_no_icon_videos",
    )
    parser.add_argument(
        "--source_root",
        type=str,
        default="",
        help="源目录根路径；输出按相对该目录的结构保存，默认自动推断",
    )
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", type=str, default="veryfast")
    parser.add_argument("--single_ratio", type=float, default=0.25)
    parser.add_argument("--multi_ratio", type=float, default=0.15)
    return parser.parse_args()


def get_logos(desc):
    if isinstance(desc.get("logos"), list):
        return desc["logos"]
    if "position" in desc:
        return [desc]
    return []


def compute_cuts(desc, width, single_ratio, multi_ratio):
    positions = [
        logo.get("position")
        for logo in get_logos(desc)
        if logo.get("position") in CORNERS
    ]
    if not positions:
        return 0, 0, 0.0, 0

    ratio = multi_ratio if len(positions) >= 2 else single_ratio
    left = any(p.endswith("_left") for p in positions)
    right = any(p.endswith("_right") for p in positions)

    left_cut = int(round(width * ratio)) if left else 0
    right_cut = int(round(width * ratio)) if right else 0
    return left_cut, right_cut, ratio, len(positions)


def get_video_fn(rec):
    return rec.get("video_fn") or rec.get("video")


def build_out_path(video_fn, output_dir, source_root):
    if source_root:
        rel = os.path.relpath(video_fn, source_root)
        if rel.startswith(".."):
            rel = os.path.basename(video_fn)
    else:
        rel = os.path.basename(video_fn)
    out_path = os.path.join(output_dir, rel)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    return out_path


def probe_size(video_fn):
    container = av.open(video_fn)
    stream = container.streams.video[0]
    size = (stream.codec_context.width, stream.codec_context.height)
    container.close()
    return size


def encode_video(video_fn, out_path, left_cut, right_cut, crf, preset):
    in_container = av.open(video_fn)
    in_stream = in_container.streams.video[0]
    width = in_stream.codec_context.width
    height = in_stream.codec_context.height

    new_width = (width - left_cut - right_cut) // 2 * 2
    if new_width <= 0:
        in_container.close()
        raise ValueError("invalid crop width")

    out_container = av.open(out_path, mode="w")
    out_stream = out_container.add_stream("libx264", rate=in_stream.average_rate)
    out_stream.width = new_width
    out_stream.height = height
    out_stream.pix_fmt = "yuv420p"
    out_stream.time_base = in_stream.time_base
    out_stream.codec_context.options = {"preset": preset, "crf": str(crf)}

    for frame in in_container.decode(in_stream):
        img = frame.to_ndarray(format="bgr24")
        img = img[:, left_cut : left_cut + new_width]
        out_frame = av.VideoFrame.from_ndarray(img, format="bgr24")
        out_frame.pts = frame.pts
        out_frame.time_base = frame.time_base
        for packet in out_stream.encode(out_frame):
            out_container.mux(packet)

    for packet in out_stream.encode(None):
        out_container.mux(packet)

    out_container.close()
    in_container.close()
    return width, new_width, height


def worker(rank, records, args):
    manifest_path = os.path.join(args.output_dir, "manifest.rank%d.jsonl" % rank)

    with open(manifest_path, "w", encoding="utf-8") as fm:
        for rec in records:
            video_fn = get_video_fn(rec)
            if not video_fn:
                print("missing video path:", rec)
                continue
            desc = parse_description(rec.get("description"))
            if desc is None:
                print("bad description:", video_fn)
                continue

            out_path = build_out_path(video_fn, args.output_dir, args.source_root)
            logos = get_logos(desc)

            try:
                old_w, old_h = probe_size(video_fn)
                left_cut, right_cut, ratio, num_corners = compute_cuts(
                    desc, old_w, args.single_ratio, args.multi_ratio
                )

                if left_cut == 0 and right_cut == 0:
                    shutil.copy2(video_fn, out_path)
                    new_w, new_h = old_w, old_h
                else:
                    old_w, new_w, old_h = encode_video(
                        video_fn,
                        out_path,
                        left_cut,
                        right_cut,
                        args.crf,
                        args.preset,
                    )
                    new_h = old_h
            except Exception as e:
                print("process failed:", video_fn, e)
                fm.write(
                    json.dumps(
                        {"video_fn": video_fn, "error": str(e)}, ensure_ascii=False
                    )
                    + "\n"
                )
                fm.flush()
                continue

            fm.write(
                json.dumps(
                    {
                        "video_fn": video_fn,
                        "out_video": out_path,
                        "logos": logos,
                        "num_corners": num_corners,
                        "cut_ratio": ratio,
                        "left_cut": left_cut,
                        "right_cut": right_cut,
                        "old_size": [old_w, old_h],
                        "new_size": [new_w, new_h],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            fm.flush()
            print(
                "[rank%d] %s left=%d right=%d -> %dx%d"
                % (rank, os.path.basename(video_fn), left_cut, right_cut, new_w, new_h)
            )


def merge_manifests(output_dir, num_workers):
    manifest_path = os.path.join(output_dir, "manifest.jsonl")
    with open(manifest_path, "w", encoding="utf-8") as fw:
        for rank in range(num_workers):
            path = os.path.join(output_dir, "manifest.rank%d.jsonl" % rank)
            if not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as fr:
                for line in fr:
                    fw.write(line)
            os.remove(path)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    records = []
    with open(args.result_jsonl, "r", encoding="utf-8") as fr:
        for line in fr:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            desc = parse_description(rec.get("description"))
            if desc is None:
                continue
            records.append(rec)

    if not args.source_root:
        video_paths = [get_video_fn(rec) for rec in records if get_video_fn(rec)]
        if video_paths:
            try:
                args.source_root = os.path.commonpath(video_paths)
            except ValueError:
                args.source_root = ""

    print("records to process:", len(records))
    print("source root:", args.source_root or "<none>")
    process_list = []
    for rank in range(args.num_workers):
        shard = records[rank :: args.num_workers]
        p = mp.Process(target=worker, args=(rank, shard, args))
        p.start()
        process_list.append(p)
    for p in process_list:
        p.join()

    merge_manifests(args.output_dir, args.num_workers)
    print("done, output:", args.output_dir)


if __name__ == "__main__":
    main()
