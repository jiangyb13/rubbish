import argparse
import cv2
import os
import json
import shutil
import subprocess
import numpy as np
from tqdm import tqdm

INPUT_JSONL = "/home/ma-user/work/g60107125/process/字幕_ocr_det.jsonl"
OUTPUT_JSONL = "/home/ma-user/work/g60107125/process/字幕_cropped.jsonl"
CROPPED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cropped")

BOX_PAD_PX = 15          # 检测框外扩的固定像素，避免残留半块文字
BOX_PAD_RATIO = 0.4      # 检测框按文字窄边比例外扩的量(四方向一致)
CLUSTER_GAP = 8          # 相邻框小于该间距则聚为同一文字区域
MIN_FRAME_COUNT = 2      # 文字区域至少在这么多帧里重复出现才裁，过滤偶发误检
MAX_CROP_RATIO = 0.8     # 单边最多裁掉画面尺寸的比例，防止极端误检把画面裁空
MAX_PAD_PX = 40          # 外扩像素上限，防止大logo/大字外扩过大
MIN_SCORE = 0.6          # 识别置信度低于该值的框当作误检丢弃
CLUSTER_MAX_AREA_RATIO = 0.5  # 聚类外接矩形面积上限(占画面比例)，防止超大框吞并其它文字


def collect_rects(results_per_frame, pad_px=BOX_PAD_PX, pad_ratio=BOX_PAD_RATIO,
                  min_score=MIN_SCORE):
    """收集所有帧的检测框，逐框外扩后返回 (外扩框, 原始框) 列表。"""
    rects = []
    for results in results_per_frame:
        for item in results:
            box = item.get("box")
            if not box:
                continue
            if not (item.get("text") or "").strip():
                continue  # 空文本的误检框直接丢弃
            score = item.get("score")
            if min_score is not None and score is not None and score < min_score:
                continue
            pts = np.asarray(box, dtype=float).reshape(-1, 2)
            x0, y0 = pts[:, 0].min(), pts[:, 1].min()
            x1, y1 = pts[:, 0].max(), pts[:, 1].max()
            glyph = min(x1 - x0, y1 - y0)
            pad = min(pad_px + pad_ratio * glyph, MAX_PAD_PX)
            rects.append(((x0 - pad, y0 - pad, x1 + pad, y1 + pad),
                          (x0, y0, x1, y1)))
    return rects


def _overlap_or_close(a, b, gap):
    return not (a[2] + gap < b[0] or b[2] + gap < a[0] or
                a[3] + gap < b[1] or b[3] + gap < a[1])


def _merge(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def cluster_rects(rects, gap=CLUSTER_GAP, max_area=None):
    """把相互重叠/邻近的矩形聚成一簇，返回每簇的外接矩形。"""
    clusters = []
    for r in rects:
        merged = False
        for i, c in enumerate(clusters):
            if _overlap_or_close(r, c, gap):
                m = _merge(r, c)
                if max_area is not None and (m[2] - m[0]) * (m[3] - m[1]) > max_area:
                    continue
                clusters[i] = m
                merged = True
                break
        if not merged:
            clusters.append(r)
    # 合并后可能产生新的重叠，再收敛一轮
    changed = True
    while changed:
        changed = False
        out = []
        for c in clusters:
            for i, o in enumerate(out):
                if _overlap_or_close(c, o, gap):
                    m = _merge(c, o)
                    if max_area is not None and (m[2] - m[0]) * (m[3] - m[1]) > max_area:
                        continue
                    out[i] = m
                    changed = True
                    break
            else:
                out.append(c)
        clusters = out
    return clusters


def _frame_boxes(results_per_frame, min_score=MIN_SCORE):
    """返回每帧**有效**检测框的矩形列表（与 collect_rects 的过滤条件一致）。

    用于统计重复出现次数时必须过滤低置信/空文本框，否则一个偶尔过阈值的
    误检会借用旁边连续出现的低分误检“刷”出重复次数，被误保留。
    """
    per_frame = []
    for results in results_per_frame:
        boxes = []
        for item in results:
            box = item.get("box")
            if not box:
                continue
            if not (item.get("text") or "").strip():
                continue
            score = item.get("score")
            if min_score is not None and score is not None and score < min_score:
                continue
            pts = np.asarray(box, dtype=float).reshape(-1, 2)
            boxes.append((pts[:, 0].min(), pts[:, 1].min(),
                          pts[:, 0].max(), pts[:, 1].max()))
        per_frame.append(boxes)
    return per_frame


def _recurrence(box, per_frame, tol=20, size_ratio=0.5):
    """统计与 box 位置相近且大小相近的检测框出现在多少帧里。"""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = x1 - x0, y1 - y0
    cnt = 0
    for boxes in per_frame:
        for bx0, by0, bx1, by1 in boxes:
            bcx, bcy = (bx0 + bx1) / 2, (by0 + by1) / 2
            bw2, bh2 = bx1 - bx0, by1 - by0
            if (abs(bcx - cx) <= tol and abs(bcy - cy) <= tol and
                    abs(bw2 - bw) <= size_ratio * max(bw, bw2) + 5 and
                    abs(bh2 - bh) <= size_ratio * max(bh, bh2) + 5):
                cnt += 1
                break
    return cnt


def _best_cuts(clusters, w, h, max_crop):
    """枚举上下裁剪量，左右侧用最优分割，返回剩余面积最大的裁剪方案。

    文字框只要整体落在某一侧的裁剪带内就算被去掉：
    top >= y1 或 bottom >= h-y0 或 left >= x1 或 right >= w-x0。
    对固定的 top/bottom，未覆盖的框按 x1 排序：left 取某个前缀的最大 x1，
    其余交给 right，枚举前缀位置即可得到该 top/bottom 下最优的左右裁剪。
    """
    top_vals = {0}
    bottom_vals = {0}
    for x0, y0, x1, y1 in clusters:
        t = int(np.ceil(y1))
        b = int(np.ceil(h - y0))
        if t <= max_crop["top"]:
            top_vals.add(t)
        if b <= max_crop["bottom"]:
            bottom_vals.add(b)

    best_area = -1.0
    best = (0, 0, 0, 0)
    for t in top_vals:
        for b in bottom_vals:
            h2 = h - t - b
            if h2 <= 0:
                continue
            rest = [c for c in clusters if not (c[3] <= t or h - c[1] <= b)]
            if not rest:
                area = w * h2
                if area > best_area or (area == best_area and t + b < sum(best)):
                    best_area = area
                    best = (t, b, 0, 0)
                continue

            rest = sorted(rest, key=lambda c: c[2])
            n = len(rest)
            suffix_min_x0 = [float("inf")] * (n + 1)
            for i in range(n - 1, -1, -1):
                suffix_min_x0[i] = min(suffix_min_x0[i + 1], rest[i][0])

            for k in range(n + 1):
                left = int(np.ceil(rest[k - 1][2])) if k > 0 else 0
                right = int(np.ceil(w - suffix_min_x0[k])) if k < n else 0
                left = max(left, 0)
                right = max(right, 0)
                if left > max_crop["left"] or right > max_crop["right"]:
                    continue
                w2 = w - left - right
                if w2 <= 0:
                    continue
                area = w2 * h2
                if (area > best_area or
                        (area == best_area and
                         t + b + left + right < sum(best))):
                    best_area = area
                    best = (t, b, left, right)

    if best_area < 0:
        return {"top": 0, "bottom": 0, "left": 0, "right": 0}
    t, b, left, right = best
    return {"top": t, "bottom": b, "left": left, "right": right}


def plan_crop(results_per_frame, frame_shape,
              pad_px=BOX_PAD_PX, pad_ratio=BOX_PAD_RATIO, gap=CLUSTER_GAP,
              min_frame_count=MIN_FRAME_COUNT, max_crop_ratio=MAX_CROP_RATIO,
              min_score=MIN_SCORE):
    """规划从上下左右各边裁掉多少像素，使画面上任何位置的文字都被去掉。

    不再要求文字贴边：对每个文字区域都可以从任意一边裁掉，最终枚举出
    剩余面积最大的组合（即裁掉的内容最少）。返回
    {"top","bottom","left","right","rects"}。
    """
    h, w = frame_shape[:2]
    plan = {"top": 0, "bottom": 0, "left": 0, "right": 0, "rects": []}
    if w <= 0 or h <= 0:
        return plan

    per_frame = _frame_boxes(results_per_frame, min_score)

    rects = collect_rects(results_per_frame, pad_px, pad_ratio, min_score)
    kept = []
    for rect, orig in rects:
        if _recurrence(orig, per_frame) >= min_frame_count:
            kept.append(rect)
    clusters = cluster_rects(kept, gap, max_area=CLUSTER_MAX_AREA_RATIO * w * h) \
        if kept else []
    plan["rects"] = [[round(v, 1) for v in c] for c in clusters]

    max_crop = {"top": int(max_crop_ratio * h), "bottom": int(max_crop_ratio * h),
                "left": int(max_crop_ratio * w), "right": int(max_crop_ratio * w)}

    # 单个区域若任何一边都无法在裁剪上限内去掉，视为超大误检，不再参与规划
    feasible = []
    for x0, y0, x1, y1 in clusters:
        need = {"top": y1, "bottom": h - y0, "left": x1, "right": w - x0}
        if any(int(np.ceil(need[e])) <= max_crop[e] for e in need):
            feasible.append((x0, y0, x1, y1))

    plan.update(_best_cuts(feasible, w, h, max_crop))
    return plan


def apply_crop(frame, plan):
    """按裁剪方案从画面中裁掉文字区域，保留中间内容。"""
    if not plan:
        return frame
    h, w = frame.shape[:2]
    top = max(0, min(plan.get("top", 0), h))
    bottom = max(0, min(plan.get("bottom", 0), h - top))
    left = max(0, min(plan.get("left", 0), w))
    right = max(0, min(plan.get("right", 0), w - left))
    return frame[top:h - bottom, left:w - right]


def _ffmpeg_exe():
    """返回可用的 ffmpeg 可执行文件路径。"""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def save_cropped_video(video_path, plan, out_path):
    """按裁剪方案逐帧裁剪，并用 ffmpeg 编码成 H.264(mp4) 写出。"""
    if not plan or not any(plan.get(k, 0) for k in ("top", "bottom", "left", "right")):
        return False
    exe = _ffmpeg_exe()
    if exe is None:
        return False
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False
    try:
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        ret, first = cap.read()
        if not ret:
            return False
        cropped = apply_crop(first, plan)
        if cropped.size == 0:
            return False
        h, w = cropped.shape[:2]
        w -= w % 2   # H.264 yuv420p 要求宽高为偶数
        h -= h % 2
        if w <= 0 or h <= 0:
            return False
        cropped = cropped[:h, :w]

        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        cmd = [
            exe, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(video_fps), "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", out_path,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            proc.stdin.write(cropped.tobytes())
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                proc.stdin.write(apply_crop(frame, plan)[:h, :w].tobytes())
        finally:
            proc.stdin.close()
            proc.wait()
        return proc.returncode == 0
    finally:
        cap.release()


def _video_shape(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        return (h, w) if w > 0 and h > 0 else None
    finally:
        cap.release()


def crop_one(item):
    """对单条推理结果做裁剪，不重新跑 OCR。"""
    video_path = item["video_fn"]
    results_per_frame = [f.get("results") or [] for f in item.get("frames") or []]
    shape = None
    if item.get("width") and item.get("height"):
        shape = (item["height"], item["width"])
    else:
        shape = _video_shape(video_path)
    if shape is None:
        return {"video_fn": video_path, "error": "cannot read video shape"}

    plan = plan_crop(results_per_frame, shape) if results_per_frame else {
        "top": 0, "bottom": 0, "left": 0, "right": 0, "rects": []}

    record = {
        "video_fn": video_path,
        "width": shape[1],
        "height": shape[0],
        "crop_plan": plan,
    }
    out_path = os.path.join(CROPPED_DIR, os.path.basename(video_path))
    if any(plan.get(k, 0) for k in ("top", "bottom", "left", "right")):
        ok = save_cropped_video(video_path, plan, out_path)
    else:
        # 无文字可裁时保留原视频，保证每条数据都有产物
        os.makedirs(CROPPED_DIR, exist_ok=True)
        shutil.copy2(video_path, out_path)
        record["copied_original"] = True
        ok = True
    record["cropped_video"] = out_path if ok else None
    return record


def _parse_args():
    ap = argparse.ArgumentParser(
        description="读取推理结果 jsonl，只做裁剪并输出新的 jsonl + 视频")
    ap.add_argument("--input-jsonl", default=INPUT_JSONL)
    ap.add_argument("--output-jsonl", default=OUTPUT_JSONL)
    ap.add_argument("--cropped-dir", default=CROPPED_DIR)
    return ap.parse_args()


def main():
    args = _parse_args()
    global CROPPED_DIR
    CROPPED_DIR = args.cropped_dir

    with open(args.input_jsonl, 'r', encoding='utf-8') as fr:
        items = [json.loads(line) for line in fr if line.strip()]

    with open(args.output_jsonl, 'w', encoding='utf-8') as fw:
        for item in tqdm(items):
            if item.get("error"):
                record = {"video_fn": item.get("video_fn"),
                          "error": item["error"]}
            else:
                try:
                    record = crop_one(item)
                except Exception as e:
                    record = {"video_fn": item.get("video_fn"),
                              "error": str(e)}
            print(record)
            fw.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
