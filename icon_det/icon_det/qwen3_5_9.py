import os

os.environ["MOX_SILENT_MODE"] = "1"
os.environ["MOX_FILE_LARGE_FILE_METHOD"] = "1"
os.environ["MOX_FILE_LARGE_FILE_PART_SIZE"] = "209715200"
import json
import argparse
import random
import traceback
import multiprocessing as mp

import decord
import moxing as mox
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description="Arguments For Latent")
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="/cache/output_jsonl_dir/merged/video_fn_all.jsonl",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="/cache/output_jsonl_dir/merged/video_fn_all_icon.jsonl",
    )
    parser.add_argument("--model_path", type=str, default="/cache/Qwen3.5-9B")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_known_args()[0]
    return args


def message_select(image1):
    SYSTEM_PROMPT = """你是一名专业的视频画面分析助手，擅长识别电视/视频画面中的台标（logo/水印），
                    并精确测量其在画面中的横向占比。画面中可能同时存在一个或多个台标，必须逐个识别。
                    你的输出必须是严格的 JSON，不要包含任何 JSON 之外的文字、解释或 Markdown 代码块标记。
                """
    USER_PROMPT = """
    请识别图片中的所有台标（可能有一个、多个或没有），逐个输出其横向占比和所在角落位置。

        【测量口径】
        - 以整幅画面宽度 W 为基准。
        - 对每个台标，w = 该台标最外侧像素到最近的画面左/右边缘的距离。
        - 横向占比 = w / W。

        【位置判定】
        - 台标中心点所在象限：top_left / top_right / bottom_left / bottom_right
        - 横跨两象限或居中：other

        【输出格式】严格返回 JSON，禁止任何多余文字：
        - 所有台标都必须放入 logos 数组，不要遗漏。
        - 没有台标时返回 {"logos": []}。
        - horizontal_ratio 为 0~1 的小数，保留 3 位。

        {
        "logos": [
            {
            "position": "<top_left | top_right | bottom_left | bottom_right | other>",
            "horizontal_ratio": <0~1 小数，保留3位>,
            "horizontal_ratio_percent": "<百分比字符串>"
            }
        ]
        }
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": USER_PROMPT},
                {
                    "type": "image",
                    "image_url": image1,
                },
            ],
        },
    ]
    return messages


def resolve_video_path(item):
    video_fn = item.get("video_fn") or item.get("video")
    if not video_fn:
        raise ValueError("missing video field: %r" % item)
    return video_fn


def sample_frame(video_path):
    vr = decord.VideoReader(video_path)
    total = len(vr)
    if total <= 0:
        raise ValueError("empty video: %s" % video_path)
    frame_idx = random.randrange(total)
    frame = vr.get_batch([frame_idx]).asnumpy()[0]
    return Image.fromarray(frame).convert("RGB"), int(frame_idx), int(total)


def read_jsonl(path):
    items = []
    with mox.file.File(path, "r", encoding="utf-8") as fr:
        for line in fr:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def worker(rank, records, output_jsonl, model_path, seed):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    random.seed(seed + rank)

    from base_vllm import QwenModel

    model = QwenModel(model_path, device_list=[0])
    tmp_jsonl = output_jsonl + ".rank%d" % rank

    with open(tmp_jsonl, "w", encoding="utf-8") as fw:
        for item in records:
            rec = dict(item)
            rec["frame_idx"] = None
            rec["total_frames"] = None
            rec["logos"] = []
            rec["description"] = None
            try:
                video_fn = resolve_video_path(item)
                img1, frame_idx, total = sample_frame(video_fn)
                rec["frame_idx"] = frame_idx
                rec["total_frames"] = total
                logos = model.inference_logos(message_select(img1))
                rec["logos"] = logos["logos"]
                rec["description"] = json.dumps(logos, ensure_ascii=False)
            except Exception:
                rec["error"] = traceback.format_exc()
                print(traceback.format_exc())
            fw.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fw.flush()


def merge_outputs(output_jsonl, num_workers):
    tmp_paths = [output_jsonl + ".rank%d" % i for i in range(num_workers)]
    with open(output_jsonl, "w", encoding="utf-8") as fw:
        for path in tmp_paths:
            if not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as fr:
                for line in fr:
                    fw.write(line)
            os.remove(path)


if __name__ == "__main__":
    args = parse_args()

    mox.file.copy_parallel(
        "s3://bucket-gx-temp/01.USERS/g60107125/models/Qwen3.5-9B/", args.model_path
    )

    records = read_jsonl(args.input_jsonl)
    print("total records:", len(records))

    if args.output_jsonl.startswith("s3://"):
        local_output_jsonl = "/cache/data_output/" + os.path.basename(args.output_jsonl)
    else:
        local_output_jsonl = args.output_jsonl

    output_dir = os.path.dirname(local_output_jsonl)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    process_list = []
    for rank in range(args.num_workers):
        shard = records[rank :: args.num_workers]
        p = mp.Process(
            target=worker,
            args=(rank, shard, local_output_jsonl, args.model_path, args.seed),
        )
        p.start()
        process_list.append(p)
    for p in process_list:
        p.join()

    merge_outputs(local_output_jsonl, args.num_workers)

    # if args.output_jsonl.startswith("s3://"):
    #     mox.file.copy_parallel(local_output_jsonl, args.output_jsonl)
