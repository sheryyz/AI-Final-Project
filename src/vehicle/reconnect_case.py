"""Two synchronized examples using saved validation tracks and CLEAR assignments."""
import argparse
from collections import defaultdict
from math import ceil

from PIL import Image, ImageDraw
from trackeval.datasets import Kitti2DBox

from .comparison import (W, H, BG, TEXT, MUTED, CARD, MINT, RED, GOLD, PALETTE, DEMO, TEMP,
                         annotate_zoom, badge, context, encode, footer, raw_frame,
                         road_mark, rule, text, timeline)
from .comparison_data import _positive_boxes
from .experiment import write_table
from .kitti import lengths
from .reconnect_audit import TRACKS, TABLE, associations, read

METHODS = ("baseline", "full")


def outputs(seq, name, folder=TRACKS):
    rows = defaultdict(dict)
    for line in (folder / name / "data" / f"{seq}.txt").read_text().splitlines():
        r = line.split()
        rows[int(r[0])][int(r[1])] = (*map(float, r[6:10]), int(r[1]), float(r[17]))
    return rows


def crop(boxes, size):
    """One crop for the entire event, with margin for labels above the car."""
    left = min(b[0] for b in boxes)
    right = max(b[2] for b in boxes)
    top = min(b[1] for b in boxes)
    bottom = max(b[3] for b in boxes)
    ratio = 900/362
    w = min(int(size[1]*ratio), ceil(max(116, (right-left)*1.32, (bottom-top)*ratio*1.65)))
    h = round(w/ratio)
    x = max(0, min(size[0]-w, round((left+right-w)/2)))
    y = max(0, min(size[1]-h, round((top+bottom-h)/2 - .09*h)))
    return x, y, w, h


def event(datasets, index, args, log, follow):
    seq, gid, start, end = args.split(",")
    gid, start, end = map(int, (gid, start, end))
    marks = _positive_boxes(seq, lengths()[seq])
    n = end - start + 1
    if not (6 <= n <= 42 and 0 <= start < end < len(marks)):
        raise ValueError("Choose a 6–42 frame interval")
    values = []
    methods = ("baseline", "support") if follow else METHODS
    for method, (dataset, folder) in zip(methods, datasets, strict=True):
        ids = associations(dataset, seq, method)[gid]
        tracks = outputs(seq, method, folder)
        values.append([tracks[f][ids[f]] if f in ids else None for f in range(start, end+1)])
    if any(h[0] is None or h[-1] is None for h in values):
        raise ValueError("Select cases with matched endpoints")
    truth = [marks[t][gid] for t in range(start, end+1)]
    region = crop(truth + [b for h in values for b in h if b], raw_frame(seq, start).size)
    stride = min(6, 70//n)
    rest = 100 - n*stride
    middle = max(range(1, n-1), key=lambda i: (values[0][i] is None and values[1][i] is not None,
                                              -abs(i-n/2)))
    hold = {0: rest//3, middle: rest//3, n-1: rest-2*(rest//3)}
    passed = index*100
    for i, gt in enumerate(truth):
        frame = start + i
        base = raw_frame(seq, frame)
        scene = context(base, region)
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        road_mark(d, 46, 42)
        title = "补充实验    /    失联后运动预测只加分" if follow else "车辆重连"
        text(d, (114, 42), f"0{index+1}    /    {title}", 25, MINT, True)
        text(d, (45, 104), "车辆重新出现时，还能接上原来的编号吗？", 42, TEXT, True)
        text(d, (1874, 40), f"KITTI  {seq}    /    F {frame:04d}", 26, TEXT, True, "rm", True)
        text(d, (1874, 96), "两侧使用相同的分块检测候选框", 24, MUTED, anchor="rm")
        speed = f"1/{stride} 速" if stride > 1 else "原速"
        badge(d, 932, 41, "定格" if i in hold else speed, GOLD if i in hold else MUTED, 22)
        record = dict(sequence=seq, gt_id=gid, frame=frame)
        for j, x in enumerate((44, 976)):
            method = methods[j]
            history = values[j][:i+1]
            hit, initial = history[-1], history[0][4]
            color = PALETTE[j]
            changed = hit and hit[4] != initial
            highlight = RED if changed else color
            record[method + "_id"] = hit[4] if hit else ""
            record[method + "_score"] = hit[5] if hit else ""
            d.rounded_rectangle((x, 154, x+899, 998), fill=CARD, radius=14)
            badge(d, x+20, 189, "AB"[j], color, 24)
            text(d, (x+91, 188), ("C-TWiX 原版", "重连修正版" if follow else "三项组合")[j], 31, TEXT, True)
            state = ("低分续接" if hit[5] < .5 else "高分检测") if hit else ""
            status = f"{state}   {hit[5]:.2f}" if hit else "当前未匹配"
            text(d, (x+875, 189), status, 26, highlight if hit else MUTED, True, "rm")
            img.paste(scene, (x, 224))
            img.paste(annotate_zoom(base, region, [hit], [gt], highlight, True), (x, 505))
            rule(d, x, x+899, 504, color, 3)
            state = f"当前编号  {hit[4]}" if hit else "当前无匹配"
            text(d, (x+28, 914), f"初始编号  {initial}      {state}", 30, TEXT, True)
            ids = [r[4] for r in history if r is not None]
            switches = sum(p != q for p, q in zip(ids, ids[1:]))
            text(d, (x+872, 914), f"切换 {switches} 次", 29, highlight, True, "rm")
            bars = [(0, 1) if not b else (1, 1) if b[4] == initial else (1, 2) for b in history]
            timeline(d, x, bars, n, color, False)
        log.append(record)
        ticks = stride + hold.get(i, 0)
        passed += ticks
        note = "虚线是未匹配车辆的标注位置。下方时间条中，灰色表示未匹配，黄色表示编号改变。"
        if i == n-1:
            a, b = values
            note = (f"比较同一侧的首尾编号。左侧 {a[0][4]} → {a[-1][4]}，"
                    f"右侧 {b[0][4]} → {b[-1][4]}。当前片段为精选案例。")
        footer(d, note, passed, 260)
        if not follow and i == n-1 and index == 0:
            img.save(TEMP / "reconnect.jpg", quality=94, subsampling=0)
        yield img, ticks


def summary(follow):
    rows = {r["method"]: r for r in read(TABLE / "summary.csv")}
    if follow:
        rows.update({r["method"]: r for r in read(TABLE.parent / "gap_support_val/summary.csv")})
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    road_mark(d, 46, 60)
    text(d, (117, 60), "KITTI Car    /    9 段合并    /    2,981 帧", 29, MINT, True)
    text(d, (45, 163), "补充实验    /    失联后，运动预测只加分" if follow else "固定分块检测候选，比较跟踪结果", 52, TEXT, True)
    for x, title in zip((84, 810, 1058, 1310, 1576), ("跟踪方案", "HOTA ↑", "IDF1 ↑", "换号 ↓", "误报 ↓")):
        text(d, (x, 302), title, 35, MUTED, True)
    methods = ("baseline", "support_state", "support") if follow else ("baseline", "state_only", "full")
    prefix = "修正版" if follow else "三项组合"
    for i, (method, title) in enumerate(zip(methods, ("原版 C-TWiX", prefix+"，仅输出高分框", prefix+"，输出续接框"))):
        y = 442 + 153*i
        d.rounded_rectangle((45, y-66, 1875, y+66), radius=12, fill=CARD)
        color = (PALETTE[0], TEXT, MINT)[i]
        text(d, (84, y), title, 40, color, True)
        for x, key in zip((810, 1058, 1310, 1576), ("HOTA", "IDF1", "IDSW", "CLR_FP")):
            v = rows[method][key]
            text(d, (x, y), f"{float(v):.2f}" if "." in v else v, 49, color, True, numbers=True)
    text(d, (53, 912), "低分框只用于延续已有车辆，两种组合输出的高分框与编号完全一致。", 33, TEXT)
    note = ("补充规则在分析首轮验证结果后提出。两段示例为精选片段，仍需新数据验证。" if follow else
            "三项改动包括低分续接、运动一致性约束和动态轨迹保留。误报按 TrackEval CLEAR 统计。")
    footer(d, note, 260, 260)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs=2, help="sequence,GT,start,end (inclusive)")
    parser.add_argument("--support", action="store_true", help="Render the exploratory follow-up")
    args = parser.parse_args()
    datasets = []
    for method in (("baseline", "support") if args.support else METHODS):
        folder = TRACKS.parent / "gap_support_val" if method == "support" else TRACKS
        dataset = Kitti2DBox({"GT_FOLDER": str(folder / "gt"), "TRACKERS_FOLDER": str(folder),
                              "TRACKERS_TO_EVAL": [method], "CLASSES_TO_EVAL": ["car"],
                              "PRINT_CONFIG": False, "SPLIT_TO_EVAL": "subset"})
        datasets.append((dataset, folder))
    log = []

    def frames():
        for i, spec in enumerate(args.cases):
            yield from event(datasets, i, spec, log, args.support)
        yield summary(args.support), 60

    name = "reconnect_support" if args.support else "reconnect"
    encode(name + ".mp4", frames(), 260)
    if not args.support:
        (TEMP / "reconnect.jpg").replace(DEMO / "reconnect.jpg")
    write_table(DEMO / (name + "_frames.csv"), log)


if __name__ == "__main__":
    main()
