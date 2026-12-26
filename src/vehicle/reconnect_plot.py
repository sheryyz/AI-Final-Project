"""Compact ablation and per-sequence figures from pooled KITTI results."""
import json

from .validation_plots import (BASE, FIG, INK, LINE, MUTED, RUST, TEAL,
                               FancyBboxPatch, finish, font_manager, label, line, page, plt, read)


NAMES = {
    "baseline": "C-TWiX 原版",
    "both": "旧版 Gate + Adaptive",
    "lower_all": "直接降低检测阈值",
    "weak": "低分续接",
    "motion": "运动约束",
    "life": "动态保留",
    "weak_motion": "低分续接 + 运动",
    "weak_life": "低分续接 + 保留",
    "motion_life": "运动 + 保留",
    "state_only": "三项组合，仅输出高分框",
    "full": "三项组合，输出续接框",
}


def shade(a, y, color):
    a.add_patch(FancyBboxPatch((.04, y-.023), .92, .046, boxstyle="round,pad=0.002,rounding_size=0.006",
                               facecolor=color, edgecolor="none", zorder=-1))


def ablation():
    rows = {r["method"]: r for r in read("reconnect_val/summary.csv")}
    policy = json.loads((BASE / "reconnect_val/policy.json").read_text(encoding="utf-8"))
    f, a = page("哪些改动改善了车辆跟踪？",
                f"同一批 YOLOX-S 分块候选框    /    9 段，2,981 帧    /    高分 ≥ 0.50，低分下限 {policy['low']:.2f}",
                "04")
    cols = (("HOTA", "HOTA ↑"), ("AssA", "AssA ↑"), ("IDF1", "IDF1 ↑"), ("IDSW", "换号 ↓"),
            ("Frag", "断轨 ↓"), ("CLR_TP", "命中 ↑"), ("CLR_FP", "误报 ↓"), ("CLR_FN", "漏检 ↓"))
    x = [.362, .444, .526, .608, .69, .778, .86, .948]
    label(a, .05, .789, "方法", 11, MUTED)
    for xx, (_, title) in zip(x, cols):
        label(a, xx, .789, title, 10, MUTED, "right")
    line(a, .047, .95, .762)
    for i, (key, name) in enumerate(NAMES.items()):
        y = .732 - .054*i
        strong = key in ("baseline", "full", "state_only")
        if strong:
            shade(a, y, "#e5f6f0" if key == "full" else "#edf3fa")
        if i in (3, 9):
            line(a, .047, .95, y+.027)
        label(a, .05, y, name, 10.8, TEAL if key == "full" else INK, bold=strong)
        for xx, (metric, title) in zip(x, cols):
            v = float(rows[key][metric])
            values = [float(r[metric]) for r in rows.values()]
            best = v == (max(values) if "↑" in title else min(values))
            s = f"{v:.2f}" if metric in ("HOTA", "AssA", "IDF1") else f"{v:,.0f}"
            label(a, xx, y, s, 11, TEAL if best else INK, "right", best or strong)
    finish(f, a, "reconnect_ablation.png",
           "绿色数字表示该列最优值。仅输出高分框时，低分观测只更新轨迹，可在相同输出框下比较编号质量。",
           "输出续接框时，低分框只能延续已有轨迹。命中、漏检和误报按 TrackEval CLEAR 统计。")


def segments():
    rows = {(r["method"], r["sequence"]): r for r in read("reconnect_val/sequences.csv")}
    seqs = sorted(seq for m, seq in rows if m == "baseline")
    f, a = page("跟踪效果在哪些序列发生了变化？",
                "原版 C-TWiX 与三项组合（输出续接框）    /    正值表示 HOTA 提高或换号减少",
                "05")
    for x, s in ((.047, "序列"), (.23, "HOTA  原版 → 组合"), (.421, "HOTA 变化"),
                 (.682, "换号次数  原版 → 组合"), (.866, "减少次数")):
        label(a, x, .78, s, 10.5, MUTED, "left" if x == .047 else "center")
    line(a, .047, .95, .755)
    for x in (.421, .866):
        a.plot((x, x), (.174, .75), linewidth=1.2, color=LINE)
    for k, xx, center, width, sign in (("HOTA", .23, .421, .088, 1), ("IDSW", .682, .866, .06, -1)):
        pairs = [(float(rows["baseline", seq][k]), float(rows["full", seq][k])) for seq in seqs]
        maximum = max(1, max(abs(u-v) for u, v in pairs))
        for i, (old, new) in enumerate(pairs):
            y = .716 - .063*i
            if k == "HOTA":
                label(a, .047, y, seqs[i], 11.5, INK, bold=True)
            v = sign * (new - old)
            c = TEAL if v > 0 else (RUST if v < 0 else MUTED)
            s = f"{old:.2f}  →  {new:.2f}" if k == "HOTA" else f"{old:.0f}  →  {new:.0f}"
            label(a, xx, y, s, 11, INK, "center")
            end = center + width * v / maximum
            if v:
                line(a, center, end, y, c, 8)
            text = f"{v:+.2f}" if k == "HOTA" else f"{v:+.0f}"
            label(a, end + (.008 if v >= 0 else -.008), y, text if v else "0", 10, c,
                  "left" if v >= 0 else "right", True)
    finish(f, a, "reconnect_sequences.png",
           "绿色代表改善，橙色代表退步。两列各自按最大绝对变化缩放，数值单位分别为分和次。",
           "分序列结果用于定位差异。总 HOTA 由 TrackEval 联合计算，不能用这九个数值的平均数替代。")


def main():
    FIG.mkdir(exist_ok=True, parents=True)
    names = {f.name for f in font_manager.fontManager.ttflist}
    fonts = ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei", "WenQuanYi Zen Hei")
    face = next((f for f in fonts if f in names), None)
    if not face:
        print("No CJK font available. Results remain available as CSV.")
        return
    plt.rcParams.update({"font.family": [face, "DejaVu Sans"], "axes.unicode_minus": False})
    ablation()
    segments()


if __name__ == "__main__":
    main()
