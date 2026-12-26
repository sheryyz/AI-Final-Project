"""Regenerate validation graphics from CSVs without loading networks or images."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

from .kitti import OUTPUT

BASE = OUTPUT / "results"
FIG = OUTPUT / "figures"
INK, MUTED, LINE = "#122839", "#455f70", "#d8e4e9"
TEAL, BLUE, RUST = "#00766b", "#345ca9", "#b54824"
ALL = "COMBINED_SEQ"
GROUPS = (("0", "ALL"), ("1", "ALL"), ("2", "ALL"),
          ("ALL", "small"), ("ALL", "medium"), ("ALL", "large"))
LABELS = ("无遮挡", "部分遮挡", "严重遮挡", "小型框", "中型框", "大型框")
Y = (.707, .62, .533, .41, .323, .236)


def read(name):
    with (BASE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def table(name):
    return {(r["source"], r.get("method"), r["occlusion"], r["height"]): r
            for r in read("strata/" + name + ".csv") if r["sequence"] == ALL}


def label(a, x, y, s, size=11, c=INK, align="left", bold=False):
    a.text(x, y, s, fontsize=size, color=c, va="center", ha=align,
           weight="bold" if bold else "normal")


def line(a, x1, x2, y, c=LINE, w=1):
    a.plot((x1, x2), (y, y), linewidth=w, color=c, solid_capstyle="round", zorder=0)


def page(title, subtitle, index):
    f = plt.figure(figsize=(12.8, 7.2), facecolor="white")
    a = f.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    a.axis("off")
    label(a, .046, .925, title, 21, bold=True)
    label(a, .047, .86, subtitle, 11, MUTED)
    label(a, .95, .92, "KITTI   /   CAR     •     " + index, 10, TEAL, "right", True)
    return f, a


def finish(f, a, name, foot1, foot2):
    line(a, .047, .952, .154)
    label(a, .047, .103, foot1, 11, INK, bold=True)
    label(a, .047, .053, foot2, 10, MUTED)
    f.savefig(FIG / name, dpi=155, facecolor="white")
    plt.close(f)


def pct(v):
    return f"{float(v):.1f}%"


def recall_chart():
    d = table("detection")
    paired = {(r["occlusion"], r["height"]): r for r in read("strata/paired.csv")
              if r["sequence"] == ALL}
    f, a = page("分块检测能找回哪些车？", "同一批标注逐个配对    /    检测分数 ≥ 0.50    /    IoU ≥ 0.50    /    9 段合并", "01")
    for x, name, align, color in ((.047, "分组", "left", MUTED), (.209, "观测数", "right", MUTED),
                                  (.649, "整图", "right", BLUE), (.734, "分块", "right", TEAL),
                                  (.84, "变化（百分点）", "right", MUTED), (.95, "找回 / 丢失", "right", MUTED)):
        label(a, x, .79, name, 10, color, align, True)
    for tick in (0, 25, 50, 75, 100):
        x = .258 + .305*tick/100
        label(a, x, .79, f"{tick}%", 9, MUTED, "center")
        a.plot((x, x), (.20, .755), color="#e4ecef", lw=.85, zorder=-1)
    line(a, .047, .95, .47)
    for group, text, y in zip(GROUPS, LABELS, Y):
        one, two = [d[s, None, *group] for s in ("yolox", "tiled")]
        x, z = float(one["recall"]), float(two["recall"])
        p = paired[group]
        label(a, .047, y, text, 12, bold=True)
        label(a, .209, y, f"{int(p['gt']):,}", 11, MUTED, "right")
        u, v = [.258 + .305*q/100 for q in (x, z)]
        line(a, u, v, y, "#a7c8ca", 4)
        a.scatter([u, v], [y, y], s=[66, 75], c=[BLUE, TEAL], edgecolors="white", zorder=3)
        label(a, .649, y, pct(x), 11, BLUE, "right")
        label(a, .734, y, pct(z), 11, TEAL, "right", True)
        label(a, .84, y, f"{z-x:+.1f}", 12, TEAL if z >= x else RUST, "right", True)
        label(a, .95, y, f"{p['recovered']} / {p['lost']}", 11, INK, "right")
    p = paired["ALL", "ALL"]
    finish(f, a, "full_recall.png",
           f"共 {int(p['gt']):,} 次车辆观测，分块找回 {p['recovered']} 次整图漏检，同时丢失 {p['lost']} 次整图命中，净变化 {int(p['net']):+,} 次。",
           "上下两组是对同一批观测的两种划分。框高按原图计算，小型框 < 40 像素，中型框 40 至不足 80 像素，大型框 ≥ 80 像素。")


def joint_chart():
    d = table("detection")
    f, a = page("遮挡与框高的交叉分析", "每格展示同一组车辆观测的整图召回率、分块召回率和变化幅度    /    9 段合并", "02")
    for col, title in enumerate(("小型框    h < 40 px", "中型框    40 ≤ h < 80 px", "大型框    h ≥ 80 px")):
        label(a, .303+col*.258, .784, title, 12, MUTED, "center", True)
    for row, occ in enumerate(("0", "1", "2")):
        y = .667-row*.192
        label(a, .046, y, LABELS[row], 13, bold=True)
        for col, h in enumerate(("small", "medium", "large")):
            x = .303+col*.258
            u, v = [d[s, None, occ, h] for s in ("yolox", "tiled")]
            before, after = float(u["recall"]), float(v["recall"])
            diff = after-before
            color = TEAL if diff >= 0 else RUST
            a.add_patch(FancyBboxPatch((x-.118, y-.081), .236, .162,
                                        boxstyle="round,pad=0.004,rounding_size=0.011",
                                        facecolor=color, linewidth=0, alpha=min(.24, .045+abs(diff)/160)))
            label(a, x, y+.041, f"{pct(before)}   →   {pct(after)}", 13, INK, "center", True)
            label(a, x, y-.002, f"{diff:+.1f} 个百分点", 11, color, "center", True)
            label(a, x, y-.045, f"n = {int(u['gt']):,}", 10, MUTED, "center")
    finish(f, a, "full_joint.png",
           "同一列对比不同遮挡级别，同一行对比不同框高。绿色为召回上升，橙色为下降。",
           "n 是车辆逐帧标注数，同一车辆可跨帧重复出现。小样本格子的比例易波动，无法据此推断因果。")


def identity_chart():
    d = table("tracking")
    f, a = page("身份切换在什么情况下发生？",
                "当前帧按真实车辆分组    /    上行是每千次匹配的切换次数，下行是切换次数与匹配数    /    数值越低越好", "03")
    blocks = (("yolox", "YOLOX-S 整图"), ("tiled", "YOLOX-S 分块"), ("permatrack", "作者框参考"))
    for j, (source, name) in enumerate(blocks):
        x = .299+j*.253
        label(a, x, .792, name, 11, MUTED, "center", True)
        for y, group in zip(Y, GROUPS):
            for i, method in enumerate(("baseline", "both")):
                r = d[source, method, *group]
                xx = x + (i-.5)*.111
                if i == 0:
                    label(a, x, y+.012, "→", 11, MUTED, "center")
                c = BLUE if not i else TEAL
                v = float(r["idsw_per_1000"]) if r["idsw_per_1000"] else None
                label(a, xx, y+.011, f"{v:.2f}" if v is not None else "—", 12, c, "center", True)
                label(a, xx, y-.022, f"{r['idsw']} / {int(r['matched']):,}", 8.8, MUTED, "center")
        if j < 2:
            a.plot((x+.127, x+.127), (.192, .808), color=LINE, lw=.9)
    for y, text in zip(Y, LABELS):
        label(a, .047, y, text, 12, bold=True)
    line(a, .047, .95, .466)
    finish(f, a, "full_identity.png",
           "箭头左侧为 C-TWiX 原版，右侧为 Gate + Adaptive。三种检测输入分别比较，匹配数会随检测覆盖率变化。",
           "同一辆车在相邻帧或间隔后换号均计入当前帧。仅统计有匹配的观测，解读切换率时应同时查看召回率。")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    families = ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei", "WenQuanYi Zen Hei")
    match = next((f for f in families if f in fonts), None)
    if not match:
        print("No Chinese font found. Keeping existing PNGs. Use the HTML explorer or install a CJK font.")
        return
    plt.rcParams.update({"font.family": [match, "DejaVu Sans"], "axes.unicode_minus": False})
    recall_chart()
    joint_chart()
    identity_chart()


if __name__ == "__main__":
    main()
