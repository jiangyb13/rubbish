import os
import shutil
import subprocess
import cv2
import numpy as np
import json
from tqdm import tqdm
from PIL import Image

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG = None
def _edge_uniform_color(rgb_np, sample_width):
    h, w = rgb_np.shape[:2]
    b = min(sample_width, h // 4, w // 4)
    results = []

    top_edge = rgb_np[0:b, :, :].reshape(-1, 3).astype(np.float64)
    bottom_edge = rgb_np[h - b:h, :, :].reshape(-1, 3).astype(np.float64)
    left_edge = rgb_np[:, 0:b, :].reshape(-1, 3).astype(np.float64)
    right_edge = rgb_np[:, w - b:w, :].reshape(-1, 3).astype(np.float64)

    for name, edge in [('top', top_edge), ('bottom', bottom_edge),
                       ('left', left_edge), ('right', right_edge)]:
        mean_c = np.mean(edge, axis=0)
        std_c = np.mean(np.std(edge, axis=0))
        lum = 0.299 * mean_c[0] + 0.587 * mean_c[1] + 0.114 * mean_c[2]  # 计算RGB颜色空间中一个像素的亮度值
        results.append({'name': name, 'mean': mean_c, 'std': std_c, 'lum': lum})

    return results


def _measure_one_border_width(rgb_np, side, border_color, threshold=20, std_limit=12):
    h, w = rgb_np.shape[:2]
    # 按该边自身的长度限制扫描范围。之前用 min(h, w)//2，竖屏视频放在横屏画布上时
    # 左右黑边可能超过短边的一半（例如 720x1280 左边黑边 369px > 360），导致检测失败
    max_scan = (w if side in ('left', 'right') else h) // 2
    rgb_f = rgb_np.astype(np.float64)

    # 边框内部沿边缘方向应该是均匀的；一旦某一行/列的标准差明显变大，
    # 说明已经进入内容区域，即使内容本身很暗也不会被当成边框继续裁掉
    width = 0
    for i in range(max_scan):
        if side == 'top':
            line = rgb_f[i, :, :]
        elif side == 'bottom':
            line = rgb_f[h - 1 - i, :, :]
        elif side == 'left':
            line = rgb_f[:, i, :]
        elif side == 'right':
            line = rgb_f[:, w - 1 - i, :]
        else:
            break

        if np.mean(np.std(line, axis=0)) > std_limit:
            break
        if np.mean(np.abs(np.mean(line, axis=0) - border_color)) > threshold:
            break
        width += 1
    # 整个扫描范围都像边缘色，说明没有找到真正的边界，不能当成边框
    if width >= max_scan:
        return 0
    return width


def _measure_dark_border_width(rgb_np, side, dark_thresh=40, min_dark_ratio=0.9):
    # 与 _measure_one_border_width 不同，这里按“暗像素占比”判断，
    # 即使黑边上压着台标/字幕（少量亮像素）也能正确识别出黑边宽度
    h, w = rgb_np.shape[:2]
    max_scan = (w if side in ('left', 'right') else h) // 2
    rgb_f = rgb_np.astype(np.float64)

    width = 0
    for i in range(max_scan):
        if side == 'top':
            line = rgb_f[i, :, :]
        elif side == 'bottom':
            line = rgb_f[h - 1 - i, :, :]
        elif side == 'left':
            line = rgb_f[:, i, :]
        elif side == 'right':
            line = rgb_f[:, w - 1 - i, :]
        else:
            break

        lum = 0.299 * line[:, 0] + 0.587 * line[:, 1] + 0.114 * line[:, 2]
        if np.mean(lum < dark_thresh) < min_dark_ratio:
            break
        width += 1

    if width >= max_scan:
        return 0
    return width


def _detect_border_edges(rgb_np, sample_width=10, std_dev_limit=25, min_border_ratio=0.01):
    h, w = rgb_np.shape[:2]
    short_side = min(h, w)
    # 选取图像中心区域（四分之一到四分之三）作为参考区域，计算该区域的平均亮度，用于后续对比
    center = rgb_np[h // 4:3 * h // 4, w // 4:3 * w // 4, :].reshape(-1, 3).astype(np.float64)
    center_lum = np.mean(0.299 * center[:, 0] + 0.587 * center[:, 1] + 0.114 * center[:, 2])

    edges = _edge_uniform_color(rgb_np, sample_width)

    border_edges = []
    for e in edges:
        if e['std'] > std_dev_limit:  # 标准差过大，颜色不均匀
            continue
        if abs(e['lum'] - center_lum) < 10:  # 与中心区域亮度相近，不是边框
            continue
        bw = _measure_one_border_width(rgb_np, e['name'], e['mean'])  # 测量边框宽度
        if bw < short_side * min_border_ratio:  # 边框太窄，不符合要求
            continue
        # 每条边单独判断类型，避免不同颜色的边取平均后互相干扰
        if e['lum'] > 230:
            border_type = 'white'  # 亮度很高，判断为白色边框
        elif e['lum'] < 25:
            border_type = 'black'  # 亮度很低，判断为黑色边框
        else:
            border_type = 'color'  # 中间亮度，判断为彩色边框
        border_edges.append({**e, 'width': bw, 'type': border_type})

    # 兜底：黑边上带台标/字幕时，标准差会超过阈值导致上面的检测漏掉。
    # 典型情况：普通检测只识别出边缘很窄的一小条（例如 9px），
    # 台标把后面的黑边打断，实际 70+px 的黑边没有裁掉。
    # 这里用暗像素占比重新测量四条边，并只在新增区域几乎纯黑时扩展，
    # 避免把画面里的暗场景内容误当成边框。
    if center_lum > 40:
        def extra_strip_stats(side, start, end):
            if side == 'right':
                strip = rgb_np[:, w - end:w - start, :]
            elif side == 'left':
                strip = rgb_np[:, start:end, :]
            elif side == 'top':
                strip = rgb_np[start:end, :, :]
            else:
                strip = rgb_np[h - end:h - start, :, :]
            if strip.size == 0:
                return 999.0, 999.0
            lum = 0.299 * strip[..., 0] + 0.587 * strip[..., 1] + 0.114 * strip[..., 2]
            return float(np.mean(lum)), float(np.percentile(lum, 90))

        detected = {e['name']: e for e in border_edges}
        for side in ('top', 'bottom', 'left', 'right'):
            bw = _measure_dark_border_width(rgb_np, side)
            if bw < short_side * min_border_ratio:
                continue
            prev = detected.get(side)
            if prev is None:
                border_edges.append({
                    'name': side, 'width': bw, 'type': 'black',
                    'mean': np.array([0.0, 0.0, 0.0]), 'std': 0.0, 'lum': 0.0,
                })
            elif prev['type'] == 'black' and bw > prev['width']:
                # 新增区域需同时满足：平均亮度低、且 90% 以上像素接近纯黑，
                # 以排除暗场景画面内容（内容通常会有一定亮度/纹理）
                mean_lum, p90_lum = extra_strip_stats(side, int(prev['width']), bw)
                if mean_lum < 10 and p90_lum < 10:
                    prev['width'] = bw

    return border_edges


def has_border(rgb_np, sample_width=10, std_dev_limit=25, min_border_ratio=0.01):
    border_edges = _detect_border_edges(rgb_np, sample_width, std_dev_limit, min_border_ratio)
    if len(border_edges) < 1:  # 至少需要1条边框边
        return None

    # 取宽度最大的边的类型作为整体类型，避免平均值失真
    widest = max(border_edges, key=lambda e: e['width'])
    return widest['type']


def get_crop_box(pil_img, border_types=('black',)):
    rgb_np = np.array(pil_img.convert("RGB"))
    border_edges = _detect_border_edges(rgb_np)
    # 只裁指定类型的边框（默认只裁黑边）。彩色/白色区域的判定容易把画面内容
    # 误判成边框，造成过度裁剪，例如输出宽度从 1132 被裁到 926
    border_edges = [e for e in border_edges if e['type'] in border_types]
    if len(border_edges) < 1:
        return None

    h, w = rgb_np.shape[:2]
    left, top, right, bottom = 0, 0, w, h

    # 每条边独立裁剪，使用各自的边框颜色和宽度
    for e in border_edges:
        bw = int(e['width'])
        print(f"{e['type'].capitalize()} border on {e['name']}, width={bw}")
        if e['name'] == 'top':
            top = max(top, bw)
        elif e['name'] == 'bottom':
            bottom = min(bottom, h - bw)
        elif e['name'] == 'left':
            left = max(left, bw)
        elif e['name'] == 'right':
            right = min(right, w - bw)

    # 坐标合法性保护
    left = min(max(left, 0), w - 1)
    top = min(max(top, 0), h - 1)
    right = min(max(right, left + 1), w)
    bottom = min(max(bottom, top + 1), h)

    # h264/yuv420p 要求宽高为偶数，奇数尺寸会被静默取整或编码失败
    if (right - left) % 2:
        right -= 1
    if (bottom - top) % 2:
        bottom -= 1

    return (left, top, right, bottom)


def crop_border(pil_img):
    box = get_crop_box(pil_img)
    if box is None:
        return pil_img
    return pil_img.crop(box)




def process_video(task):
    video_rel, input_base, save_dir = task
    # 多进程下关闭 OpenCV 内部线程，避免线程超卖
    cv2.setNumThreads(1)

    video_path = video_rel if os.path.isabs(video_rel) else os.path.join(input_base, video_rel)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return video_rel, 'fail', f"无法打开视频: {video_path}"

    writer = None
    tmp_path = None
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        # 取视频中间帧检测边框，比首帧更稳定，得到统一裁剪框保证输出尺寸一致
        mid_idx = total_frames // 2 if total_frames > 0 else 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
        ok, mid_frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, mid_frame = cap.read()
        if not ok:
            return video_rel, 'fail', f"读取失败: {video_path}"

        # 输出保持相对路径目录结构
        if os.path.isabs(video_rel):
            save_rel = os.path.basename(video_rel)
        else:
            save_rel = os.path.normpath(video_rel)
        save_path = os.path.join(save_dir, save_rel)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        tmp_path = save_path + ".tmp.mp4"

        box = get_crop_box(Image.fromarray(cv2.cvtColor(mid_frame, cv2.COLOR_BGR2RGB)))
        if box is None:
            # 没有黑边也要输出，避免数据缺失。直接复制原文件，不重新编码，
            # 保证画质/帧数完全一致，也避免奇数尺寸导致 h264 编码失败
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                os.link(video_path, tmp_path)
                os.replace(tmp_path, save_path)
            except OSError:
                shutil.copyfile(video_path, tmp_path)
                os.replace(tmp_path, save_path)
            return video_rel, 'same', ""

        left, top, right, bottom = box
        out_w, out_h = right - left, bottom - top
        writer = cv2.VideoWriter(
            tmp_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (out_w, out_h)
        )

        # 从头重新逐帧裁剪写出
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cropped = frame[top:bottom, left:right]
            if cropped.shape[1] != out_w or cropped.shape[0] != out_h:
                cropped = cv2.resize(cropped, (out_w, out_h))
            writer.write(cropped)

        writer.release()
        writer = None

        # opencv 只能写 mp4v(vscode 无法预览)，用 ffmpeg 转成 h264
        if FFMPEG:
            subprocess.run(
                [FFMPEG, '-y', '-loglevel', 'error', '-i', tmp_path,
                 '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', save_path],
                check=True,
            )
            if os.path.exists(save_path):
                os.remove(tmp_path)
        else:
            os.replace(tmp_path, save_path)
        return video_rel, 'ok', ""
    except Exception as ex:
        return video_rel, 'fail', f"{type(ex).__name__}: {ex}"
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor, as_completed

    parser = argparse.ArgumentParser(description="批量裁剪视频黑边")
    parser.add_argument("--input-jsonl",
                        default="/home/ma-user/work/g60107125/process/ID_cross_train_data_v1/merge_qf_data.jsonl")
    parser.add_argument("--input-base", default="/cache/base_data")
    parser.add_argument("--save-dir", default="/cache/output/has_border")
    parser.add_argument("--workers", type=int,
                        default=int(os.environ.get("HAS_BORDER_WORKERS", min(48, os.cpu_count() or 1))))
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    with open(args.input_jsonl, 'r', encoding='utf-8') as fr:
        items = [json.loads(line) for line in fr if line.strip()]

    tasks = [(item["video_fn"], args.input_base, args.save_dir) for item in items]
    crop_count = 0
    same_count = 0
    fail_count = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor, \
            tqdm(total=len(tasks), desc="crop", unit="v") as pbar:
        # 用 as_completed 而不是 map：任意一个视频处理完就更新进度，
        # 不会因为按输入顺序等待前面的慢任务而看起来“进度条不动”
        futures = [executor.submit(process_video, task) for task in tasks]
        for future in as_completed(futures):
            video_rel, status, msg = future.result()
            if status == 'ok':
                crop_count += 1
            elif status == 'same':
                same_count += 1
            else:
                fail_count += 1
                pbar.write(f"[ERROR] {video_rel}: {msg}")
            pbar.set_postfix(crop=crop_count, same=same_count, fail=fail_count, refresh=False)
            pbar.update(1)

    print(f"完成: 裁剪 {crop_count}，无黑边原样输出 {same_count}，失败 {fail_count}，共 {len(tasks)}")


if __name__ == "__main__":
    main()
