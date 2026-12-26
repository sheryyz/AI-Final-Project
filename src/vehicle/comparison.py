"""Synchronized KITTI defense reel and uncut comparison. All data is local.

One tick is 0.1 s. Only real frames are used, with slower sections implemented
by repetition, never by optical-flow synthesis. Images remain at original aspect.
"""
import argparse
from collections import defaultdict, deque
import csv
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

from .kitti import DATA, ROOT, OUTPUT
from .render import read_tracks

DEMO = OUTPUT / "demo"
TEMP = ROOT / ".cache/video"
W, H = 1920, 1080
BG, CARD, RULE = "#09131f", "#132536", "#314759"
TEXT, MUTED, SOFT = "#f4f8fa", "#b7c9d6", "#88a1b4"
AMBER, MINT, RED = "#ffb973", "#58ebc2", "#ff816d"
GOLD, WHITE = "#ffdb85", "#ffffff"
PALETTE = AMBER, MINT
CREDIT = "KITTI  ·  Geiger et al.  /  CC BY-NC-SA 3.0"
CJK = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"


@dataclass(frozen=True)
class Clip:
    seq: str
    start: int
    end: int
    targets: tuple
    crop: tuple
    title: str
    detail: str
    step: int
    holds: tuple
    tracking: bool = False

    def timeline(self):
        """Source frame, display ticks, is pause. No skipped transitions."""
        extra = dict(self.holds)
        for n in range(self.start, self.end + 1):
            yield n, self.step, False
            if n in extra:
                yield n, extra[n], True


CLIPS = (
    Clip("0008", 132, 157, (13, 8), (516, 150, 132),
         "远处的两辆车，整图检测漏掉了多少？",
         "前方两辆车的标注框都不到 22 像素高", 3, ((157, 22),)),
    Clip("0007", 762, 775, (59,), (488, 124, 324),
         "部分遮挡时，还能检出这辆银色车吗？",
         "观察从画面中间向右移动的银色车", 4, ((775, 24),)),
    Clip("0007", 119, 143, (10,), (598, 115, 644),
         "同一辆红车，编号能保持不变吗？",
         "只改变关联方法，两侧使用完全相同的分块检测框", 3,
         ((141, 15), (142, 20), (143, 10)), True),
)


@lru_cache(None)
def font(size, bold=False, numbers=False):
    files = (["segoeuib.ttf" if bold else "segoeui.ttf"] if numbers else []) + [
        "msyhbd.ttc" if bold else "msyh.ttc", "simhei.ttf"]
    for f in files:
        if (CJK / f).exists():
            return ImageFont.truetype(str(CJK / f), size)
    for base in ("/usr/share/fonts/opentype/noto", "/Library/Fonts"):
        for f in ("NotoSansCJK-Regular.ttc", "PingFang.ttc"):
            p = Path(base) / f
            if p.exists():
                return ImageFont.truetype(str(p), size)
    raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK before rendering.")


def text(draw, pos, msg, size, color=TEXT, bold=False, anchor="lm", numbers=False):
    draw.text(pos, str(msg), fill=color, font=font(size, bold, numbers), anchor=anchor)


def rule(d, x1, x2, y, color=RULE, width=2):
    d.line((x1, y, x2, y), fill=color, width=width)


def badge(d, x, y, title, color, size=23):
    face = font(size, True)
    width = round(face.getlength(title)) + 34
    d.rounded_rectangle((x, y-21, x+width, y+21), radius=8, fill=color)
    text(d, (x+width//2, y-1), title, size, BG, True, "mm")
    return x + width


def road_mark(d, x, y):
    for i, c in enumerate((MINT, "#b2f9e7", MINT)):
        d.polygon([(x+i*15, y+16), (x+11+i*15, y-16), (x+19+i*15, y-16),
                   (x+8+i*15, y+16)], fill=c)


def footer(d, note, pos, total):
    rule(d, 44, W-44, 1008)
    text(d, (45, 1041), note, 24, MUTED)
    text(d, (1875, 1041), CREDIT, 21, SOFT, anchor="rm", numbers=True)
    d.rectangle((0, 1073, W, H), fill=RULE)
    d.rectangle((0, 1073, round(W*pos/total), H), fill=MINT)


def raw_frame(seq, n):
    with Image.open(DATA / "images" / seq / f"{n:06d}.png") as raw:
        return raw.convert("RGB")


def project(box, src, dst):
    x, y, w, h = src
    a, b, width, height = dst
    return tuple(round(q) for q in (a+(box[0]-x)*width/w, b+(box[1]-y)*height/h,
                                     a+(box[2]-x)*width/w, b+(box[3]-y)*height/h))


def outline(d, rect, color, width=3):
    x, y, r, b = rect
    d.rectangle((x-1, y-1, r+1, b+1), outline="#101924", width=width+2)
    d.rectangle(rect, outline=color, width=width)


def dashed(d, rect):
    x, y, r, b = rect
    for c, thick in ((BG, 7), (WHITE, 3)):
        for start in range(x, r, 19):
            for z in (y, b):
                d.line((start, z, min(start+11, r), z), fill=c, width=thick)
        for start in range(y, b, 19):
            for z in (x, r):
                d.line((z, start, z, min(start+11, b)), fill=c, width=thick)


def corners(d, rect):
    x, y, r, b = rect
    length = min(22, (b-y)//3)
    for i, sx in ((x, 1), (r, -1)):
        for j, sy in ((y, 1), (b, -1)):
            path = [(i+sx*length, j), (i, j), (i, j+sy*length)]
            d.line(path, fill=BG, width=8)
            d.line(path, fill=WHITE, width=4)


def make_projector(seq):
    """Resolve both track files once. Trajectories use only preceding frames."""
    models = ("yolox_val/baseline", "tiled_val/both")
    return [read_tracks(OUTPUT / "runs" / tag / "data" / f"{seq}.txt") for tag in models]


def live_image(raw, cars, history, n, color):
    width = 1464
    height = round(raw.height * width / raw.width)
    pic = raw.resize((width, height), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(pic)
    labels = []
    box_src = (0, 0, *raw.size)
    box_dst = (0, 0, *pic.size)
    for tid, (x1, y1, x2, y2) in sorted(cars, key=lambda c: c[1][0]):
        rect = project((x1, y1, x2, y2), box_src, box_dst)
        x, y, r, b = rect
        trail = history[tid]
        if trail and trail[-1][0] != n-1:
            trail.clear()
        trail.append((n, ((x+r)//2, b)))
        if len(trail) > 1:
            line = [point for _, point in trail]
            d.line(line, fill=BG, width=5)
            d.line(line, fill=color, width=2)
        outline(d, rect, color, 3)
        title = f"ID {tid}"
        w = int(font(19, True, True).getlength(title)) + 18
        tx = max(0, min(width-w-1, (x+r-w)//2))
        ty = max(0, y-33)
        while ty > 0 and any(l < tx+w+3 and tx < l+span+3 and abs(ty-t) < 33
                             for l, t, span, *_ in labels):
            ty = max(0, ty-33)
        labels.append((tx, ty, w, title, (x+r)//2, y))
    for tx, ty, w, title, cx, top in labels:
        d.line((tx+w//2, ty+25, cx, top), fill=color, width=2)
        d.rounded_rectangle((tx, ty, tx+w, ty+29), 4, fill=color)
        text(d, (tx+w//2, ty+14), title, 19, BG, True, "mm", True)
    return pic


def frame_hits(row, source):
    return sum(box is not None for box in row[source].values())


def overview(records, start, end, intro=False):
    seq = "0008"
    tracks = make_projector(seq)
    history = [defaultdict(lambda: deque(maxlen=14)) for _ in tracks]
    observed = hit_a = hit_b = 0
    for n in range(start, end+1):
        row = records[n]
        raw = raw_frame(seq, n)
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        road_mark(d, 46, 48)
        text(d, (118, 48), "车辆检测与跟踪", 38, TEXT, True)
        text(d, (418, 51), "同帧对照" if intro else "完整序列对照", 27, MUTED)
        text(d, (1874, 50), f"KITTI  0008     /     F {n:04d}     /     1.0×", 27, TEXT, True, "rm", True)
        gt = len(row["gt"])
        tot = [frame_hits(row, src) for src in ("yolox", "tiled")]
        observed += gt
        hit_a += tot[0]
        hit_b += tot[1]
        for j, (cars, color, hits) in enumerate(zip(tracks, PALETTE, (hit_a, hit_b))):
            y = 97 + j*455
            pic = live_image(raw, cars.get(n, []), history[j], n, color)
            img.paste(pic, (34, y))
            d.rectangle((1508, y, 1886, y+pic.height-1), fill=CARD)
            d.rectangle((1508, y, 1514, y+pic.height-1), fill=color)
            badge(d, 1541, y+47, ("A   原始方案", "B   改进方案")[j], color)
            text(d, (1541, y+115), ("整图检测", "分块检测")[j], 37, TEXT, True)
            text(d, (1541, y+164), ("C-TWiX 原版", "C-TWiX + Gate + Adaptive")[j], 23, MUTED)
            rule(d, 1541, 1854, y+202)
            text(d, (1541, y+248), "本帧命中", 25, MUTED)
            text(d, (1854, y+247), f"{tot[j]} / {gt}" if gt else "—", 39, color, True, "rm", True)
            text(d, (1541, y+310), "片段累计召回率" if intro else "累计召回率", 24, MUTED)
            text(d, (1854, y+359), f"{100*hits/observed:.1f}%" if observed else "—",
                 51, TEXT, True, "rm", True)
            rule(d, 1541, 1854, y+405, RULE, 9)
            if hits:
                rule(d, 1541, 1541 + round(313*hits/observed), y+405, color, 9)
        note = ("请留意正前方的两辆小车。上下画面同步，彩框和编号来自跟踪器，右侧统计检测命中。" if intro else
                "彩框显示全部跟踪结果。本帧命中为正确检出数 / 有效标注数，编号只在本侧比较。")
        footer(d, note, n-start+1, 430 if intro else end-start+1)
        yield img, 1


def encode(name, sequence, ticks):
    import imageio_ffmpeg

    TEMP.mkdir(exist_ok=True, parents=True)
    DEMO.mkdir(exist_ok=True, parents=True)
    path = TEMP / name
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "10",
               "-i", "pipe:0", "-an", "-vf",
               "fps=30,scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "18",
               "-g", "60", "-maxrate", "9M", "-bufsize", "18M", "-movflags", "+faststart",
               "-metadata", "title=KITTI Car - YOLOX-S and C-TWiX",
               "-metadata", "comment=KITTI images by A. Geiger et al. / CC BY-NC-SA 3.0 / "
               "https://www.cvlibs.net/datasets/kitti/ / annotated and cropped",
               str(path)]
    written = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE, cwd=TEMP) as process:
        for img, repeat in sequence:
            if img.size != (W, H) or img.mode != "RGB" or repeat <= 0:
                raise ValueError("Invalid frame")
            raw = img.tobytes()
            for _ in range(repeat):
                process.stdin.write(raw)
            written += repeat
            if written % 50 < repeat:
                print(f"{name}  {written}/{ticks}", flush=True)
        process.stdin.close()
        code = process.wait()
    if code or written != ticks:
        raise RuntimeError(f"Encoder returned {code}; produced {written}/{ticks} ticks")
    path.replace(DEMO / name)



def crop_rect(clip, raw):
    x, y, w = clip.crop
    h = round(w * 362/900)
    return x, min(y, raw.height-h), w, h


def context(raw, region):
    """Both panes use exactly this same full field and source-pixel rectangle."""
    x, y, width, height = region
    w = 900
    h = round(raw.height * w / raw.width)
    pic = raw.resize((w, h), Image.Resampling.LANCZOS)
    rect = project((x, y, x+width, y+height), (0, 0, *raw.size), (0, 0, w, h))
    shade = Image.new("L", pic.size, 58)
    ImageDraw.Draw(shade).rectangle(rect, fill=0)
    pic.paste(BG, (0, 0, w, h), shade)
    p = ImageDraw.Draw(pic)
    p.rectangle(rect, outline=WHITE, width=1)
    corners(p, rect)
    return pic


def annotate_zoom(raw, region, actual, truth, color, tracking):
    x, y, w, h = region
    pic = raw.crop((x, y, x+w, y+h)).resize((900, 362), Image.Resampling.BICUBIC)
    p = ImageDraw.Draw(pic)
    for hit, gt in zip(actual, truth, strict=True):
        box = project(hit or gt, region, (0, 0, *pic.size))
        if hit is None:
            dashed(p, box)
            continue
        outline(p, box, color, 5)
        left, top, right, _ = box
        title = f"ID {hit[4]}" if tracking else f"{hit[4]:.2f}"
        size = 31 if tracking else 23
        tag_w = round(font(size, True, True).getlength(title)) + 21
        tag_h = size + 13
        tx = max(0, min(899-tag_w, (left+right-tag_w)//2))
        ty = max(0, top-tag_h+1)
        p.rounded_rectangle((tx, ty, tx+tag_w, ty+tag_h), radius=5, fill=color)
        text(p, (tx+tag_w/2, ty+tag_h/2-1), title, size, BG, True, "mm", True)
    return pic


def timeline(d, x, values, count, color, tracking):
    """One segment per real observation; display holds never add hits."""
    spacing = 842 / count
    for i in range(count):
        left = x+28+round(spacing*i)
        right = x+28+round(spacing*(i+1))-4
        fill = RULE
        if i < len(values):
            if tracking:
                fill = color if values[i] == values[0] else RED
            else:
                good, total = values[i]
                fill = (color if good == total else (GOLD if good else "#657788"))
        d.rounded_rectangle((left, 965, right, 978), radius=3, fill=fill)


def evidence(records, ids, clip, n, side):
    row = records[n]
    truth = [row["gt"][g] for g in clip.targets]
    if clip.tracking:
        hit = ids[n][("baseline", "both")[side]]
        if hit is None:
            raise ValueError(f"Target not matched at {clip.seq}/{n}")
        return truth, [hit], hit[4]
    hits = [row[("yolox", "tiled")[side]][g] for g in clip.targets]
    return truth, hits, (sum(v is not None for v in hits), len(hits))


def chapter(index, records, ids, offset, audit):
    clip = CLIPS[index]
    histories = [[], []]
    elapsed = offset
    for n, repeat, hold in clip.timeline():
        raw = raw_frame(clip.seq, n)
        crop = crop_rect(clip, raw)
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        road_mark(d, 46, 42)
        title = ("小目标检测", "遮挡检测", "车辆跟踪")[index]
        text(d, (114, 42), f"0{index+1}    /    {title}", 25, MINT, True)
        text(d, (45, 104), clip.title, 44, TEXT, True)
        speed = ("1/3 速", "1/4 速", "1/3 速")[index]
        text(d, (1874, 40), f"KITTI  {clip.seq}    /    F {n:04d}", 26, TEXT, True, "rm", True)
        text(d, (1874, 96), clip.detail, 24, MUTED, anchor="rm")
        badge(d, 879, 41, "定格" if hold else speed, GOLD if hold else "#c0d3df", 22)
        full = context(raw, crop)
        panel_names = (("C-TWiX 原版", "Gate + Adaptive") if clip.tracking
                       else ("整图检测", "重叠分块检测"))
        sample = dict(sequence=clip.seq, frame=n, gt_ids=" ".join(map(str, clip.targets)),
                      comparison="tracking" if clip.tracking else "detection")
        for side, x in enumerate((44, 976)):
            truth, hits, value = evidence(records, ids, clip, n, side)
            history = histories[side]
            if not hold:
                history.append(value)
            sample[("original", "modified")[side]] = value if clip.tracking else value[0]
            changed = clip.tracking and history[0] != value
            color = PALETTE[side]
            highlight = RED if changed else color
            d.rounded_rectangle((x, 154, x+899, 998), fill=CARD, radius=14)
            badge(d, x+20, 189, ("A", "B")[side], color, 24)
            text(d, (x+91, 188), panel_names[side], 31, TEXT, True)
            if clip.tracking:
                status = f"ID {value}" + ("   换号" if changed else "   保持")
            else:
                status = f"本帧命中   {value[0]} / {value[1]}"
            text(d, (x+875, 189), status, 26, highlight, True, "rm")
            img.paste(full, (x, 224))
            zoom = annotate_zoom(raw, crop, hits, truth, highlight, clip.tracking)
            img.paste(zoom, (x, 505))
            rule(d, x, x+899, 504, color, 3)
            if clip.tracking:
                initial = history[0]
                event_count = sum(a != b for a, b in zip(history, history[1:]))
                left = f"初始编号  {initial}      当前编号  {value}"
                right = f"切换 {event_count} 次"
            else:
                hit_total = sum(v[0] for v in history)
                possible = sum(v[1] for v in history)
                left = f"累计命中   {hit_total} / {possible}"
                right = f"漏检 {possible-hit_total} 次"
            text(d, (x+28, 914), left, 30, TEXT, True)
            text(d, (x+872, 914), right, 29, highlight, True, "rm")
            timeline(d, x, history, clip.end-clip.start+1, color, clip.tracking)
        if clip.tracking:
            note = ("各自独立编号。请比较同一侧的红车编号是否改变。" if n < 141 else
                    "下一帧请看红车编号，左侧为 12，右侧为 13。" if n == 141 else
                    "第 142 帧，左侧红车从 ID 12 换成 ID 16，右侧仍是 ID 13。")
        else:
            note = "上方白框为放大区域。下方虚线标出漏检车辆，彩色实线为检出框，数字为置信度。"
            if hold:
                note = ("虚线表示漏检。两车共出现 52 次，整图漏检 52 次，分块漏检 2 次。" if index == 0 else
                        "银色车连续出现 14 帧，整图均未检出，分块每帧都检出。")
        if not hold:
            audit.append(sample)
        elapsed += repeat
        footer(d, note, elapsed, 430)
        yield img, repeat
    if clip.tracking:
        if histories != [[12]*23 + [16]*2, [13]*25]:
            raise ValueError("Tracking predictions changed; update the commentary")
    else:
        totals = [sum(v[0] for v in values) for values in histories]
        if totals != ([0, 50] if index == 0 else [0, 14]):
            raise ValueError("Changed detection totals; review the examples")



def result_row(file, **fields):
    with (OUTPUT / "results" / file).open(encoding="utf-8-sig", newline="") as f:
        row, = (r for r in csv.DictReader(f) if r["sequence"] == "COMBINED_SEQ"
                and all(r[key] == value for key, value in fields.items()))
    return row


def summary_frame():
    """Keep the aggregate slide tied to the same four tables as the analysis."""
    a, b = [result_row("detection_val/summary.csv", source=s) for s in ("yolox", "tiled")]
    sa, sb = [result_row("strata/detection.csv", source=s, occlusion="ALL", height="small")
              for s in ("yolox", "tiled")]
    ta = result_row("yolox_val/summary.csv", method="baseline")
    tb = result_row("tiled_val/summary.csv", method="both")
    control = result_row("tiled_val/summary.csv", method="baseline")
    if (a["frames"], a["gt"]) != (b["frames"], b["gt"]) or sa["gt"] != sb["gt"]:
        raise ValueError("Mismatched validation populations")
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    road_mark(d, 47, 55)
    text(d, (116, 54), "KITTI Car    /    九段验证集汇总", 27, MINT, True)
    text(d, (1874, 54), f'{int(a["frames"]):,} 帧     /     {int(a["gt"]):,} 次车辆观测',
         27, MUTED, anchor="rm")
    text(d, (45, 136), "分块检测找回更多小目标，整套方案的换号次数也增加了", 49, TEXT, True)
    text(d, (75, 251), "评测指标", 31, MUTED, True)
    badge(d, 695, 251, "A", AMBER, 25)
    text(d, (768, 251), "整图 + 原版 C-TWiX", 32, AMBER, True)
    badge(d, 1298, 251, "B", MINT, 25)
    text(d, (1372, 251), "分块 + Gate + Adaptive", 32, MINT, True)
    rows = (
        ("小目标召回率", "标注框高 < 40 px", sa["recall"], sb["recall"], "%"),
        ("整体召回率", "全部有效车辆", a["recall"], b["recall"], "%"),
        ("跟踪 HOTA", "越高越好", ta["HOTA"], tb["HOTA"], ""),
        ("身份切换次数", "越少越好", ta["IDSW"], tb["IDSW"], "次"),
    )
    for j, (title, tip, v1, v2, unit) in enumerate(rows):
        y = 358 + 132*j
        d.rounded_rectangle((45, y-59, 1875, y+59), radius=13, fill=CARD)
        text(d, (75, y), title, 36, TEXT, True)
        text(d, (335, y), tip, 25, MUTED)
        for axis, v, color in ((694, v1, AMBER), (1297, v2, MINT)):
            number = v if unit == "次" else f"{float(v):.2f}{unit}"
            text(d, (axis, y-2), number, 56, color, True, numbers=True)
            if unit == "次":
                text(d, (axis+90, y), unit, 28, MUTED)
            else:
                rule(d, axis+240, axis+488, y, RULE, 14)
                rule(d, axis+240, axis+240+round(248*float(v)/100), y, color, 14)
        text(d, (1240, y), "→", 40, SOFT, True, "mm")
    text(d, (49, 896), "只改变关联方法", 30, MINT, True)
    text(d, (49, 956),
         f'固定分块检测，原版换成 Gate + Adaptive 后，身份切换从 {control["IDSW"]} 次降至 {tb["IDSW"]} 次，'
         f'HOTA 从 {float(control["HOTA"]):.2f} 降至 {float(tb["HOTA"]):.2f}。', 32, TEXT)
    footer(d, "前面三个片段是精选案例。汇总使用全部九段结果，检测置信度和 IoU 阈值均为 0.50。", 430, 430)
    return img


def defense(records, ids, audit):
    yield from overview(records["0008"], 82, 131, intro=True)
    for i, clip in enumerate(CLIPS):
        for img, ticks in chapter(i, records[clip.seq], ids, (50, 150, 230)[i], audit):
            if i == 0 and audit[-1]["frame"] == clip.end and ticks != clip.step:
                img.save(TEMP / "defense_comparison.jpg", quality=94, subsampling=0)
            yield img, ticks
    yield summary_frame(), 80


def main():
    from .comparison_data import detection, track_target

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("all", "defense", "uncut"), default="all")
    args = parser.parse_args()
    records = {"0008": detection("0008")}
    if args.only != "uncut":
        records["0007"] = detection("0007")
        clip = CLIPS[2]
        ids = track_target(clip.seq, clip.targets[0], clip.start, clip.end)
        audit = []
        encode("defense_comparison.mp4", defense(records, ids, audit), 430)
        (TEMP / "defense_comparison.jpg").replace(DEMO / "defense_comparison.jpg")
        with (DEMO / "comparison_frames.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(audit[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(audit)
    if args.only != "defense":
        encode("0008_comparison.mp4", overview(records["0008"], 0, 389), 390)


if __name__ == "__main__":
    main()
