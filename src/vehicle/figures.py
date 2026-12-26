"""Rebuild presentation-ready evidence from the measured CSVs and tracks."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from .kitti import DATA, OUTPUT
from .detection_eval import overlap

FIGS = OUTPUT / "figures"
RES = OUTPUT / "results"
INK = "#183246"
GRAY = "#51697a"
GREEN = "#008376"
ORANGE = "#c65322"
BLUE = "#3066af"


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def chart():
    scores = {r["method"]: r for r in rows(RES / "permatrack_val" / "summary.csv")}
    names = ["baseline", "gate", "adaptive", "both"]
    labels = ["C-TWiX", "+ Gate", "+ Adaptive", "+ Both"]
    colors = [GRAY, BLUE, "#795aa5", GREEN]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.subplots_adjust(left=.13, right=.96, bottom=.2, top=.73, wspace=.23)
    fig.text(.05, .89, "Identity switches and tracking accuracy", weight="bold", size=20)
    fig.text(.05, .83, "KITTI Car    /    9 validation sequences    /    2,981 frames    /    PermaTrack detections",
             color=GRAY, size=11)
    y = np.arange(len(names))[::-1]
    left, right = axes
    for a in axes:
        a.set_ylim(-.65, 3.65)
        a.set_yticks(y, [])
        a.tick_params(length=0, colors=GRAY, pad=8)
        a.set_axisbelow(True)
        a.grid(axis="x", color="#dce4eb")
        for spine in a.spines.values():
            spine.set_visible(False)
    left.set_yticks(y, labels)
    left.set_title("ID switches  /  lower is better", loc="left", pad=9, weight="bold")
    left.set_xlim(0, 19)
    left.set_xticks(range(0, 19, 4))
    right.set_title("HOTA  /  change from baseline, points", loc="left", pad=9, weight="bold")
    right.axvline(0, color=GRAY, lw=1.3)
    right.set_xlim(-.043, .043)
    right.set_xticks([-.04, -.02, 0, .02, .04])
    base = float(scores["baseline"]["HOTA"])
    for i, (key, c) in enumerate(zip(names, colors)):
        ids = int(scores[key]["IDSW"])
        delta = float(scores[key]["HOTA"]) - base
        left.barh(y[i], ids, height=.45, color=c)
        left.text(ids+.55, y[i], str(ids), va="center", color=c, weight="bold", size=12)
        right.plot([0, delta], [y[i], y[i]], color=c, lw=3)
        right.scatter([delta], [y[i]], s=95, c=c, zorder=3)
        dx = -.002 if delta < 0 else .002
        right.text(delta+dx, y[i], f"{delta:+.4f}" if i else f"{base:.4f} baseline",
                   color=c, ha="right" if delta < 0 else "left", va="center", weight="bold")
    net = int(scores["both"]["IDSW"]) - int(scores["baseline"]["IDSW"])
    best = max(range(len(names)), key=lambda i: float(scores[names[i]]["HOTA"]))
    fig.text(.05, .055, f"Both vs. baseline    /    {net:+d} ID switches         Highest HOTA    /    {labels[best].lstrip('+ ')}",
             color=INK, size=11)
    fig.savefig(FIGS / "ablation.png", dpi=175)
    plt.close(fig)


def selection(file, t, gt_id=None):
    items = []
    for line in file.read_text().splitlines():
        values = line.split()
        if int(values[0]) != t or values[2] != "Car":
            continue
        if gt_id is None or int(values[1]) == gt_id:
            items.append([*map(float, values[6:10]), int(values[1])])
    return np.array(items)


def case():
    # Use the same crop in both rows; select boxes by overlap with KITTI ID 14.
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
    fig.subplots_adjust(left=.05, right=.95, bottom=.135, top=.77, wspace=.06, hspace=.34)
    fig.text(.05, .91, "One vehicle, three consecutive frames", weight="bold", size=20)
    fig.text(.05, .855, "KITTI 0002    /    Ground truth car 14    /    PermaTrack detections    /    Identical crops",
             color=GRAY, size=11)
    ids = [[], []]
    for col, t in enumerate((128, 129, 130)):
        image = plt.imread(DATA / "images/0002" / f"{t:06d}.png")
        gt = selection(DATA / "gt/label_02/0002.txt", t, 14)[0, :4]
        for row, (key, name) in enumerate([("baseline", "C-TWiX"), ("both", "Gate + Adaptive")]):
            a = axes[row, col]
            opts = selection(OUTPUT / "runs/permatrack_val" / key / "data/0002.txt", t)
            ious = overlap(gt, opts[:, :4])
            if ious.max() < .5:
                raise ValueError(f"Missing match in frame {t}")
            x, y, x2, y2, tid = opts[ious.argmax()]
            ids[row].append(int(tid))
            color = ORANGE if int(tid) != ids[row][0] else GREEN
            a.imshow(image)
            a.set_xlim(632, 780)
            a.set_ylim(222, 143)
            a.axis("off")
            a.add_patch(Rectangle((x, y), x2-x, y2-y, lw=2.2, fill=False, ec=color))
            a.text(x, y-2, f"ID {int(tid)}", fontsize=10, weight="bold", color="white",
                   va="bottom", bbox=dict(facecolor=color, edgecolor="none", pad=2))
            a.set_title(f"{name}    /    {t}", loc="left", fontsize=11, weight="bold", color=INK)
    before, after = (" → ".join(map(str, seq)) for seq in ids)
    fig.text(.05, .065, f"Original prediction  {before}      /      Modified prediction  {after}", size=12, weight="bold")
    fig.text(.05, .022, "Cropped and annotated KITTI images  ·  Geiger, Lenz et al.  ·  cvlibs.net/datasets/kitti  ·  CC BY-NC-SA 3.0",
             color=GRAY, size=9)
    fig.savefig(FIGS / "case_0002.png", dpi=165)
    plt.close(fig)


def pr_curve(path):
    seq = path.name.split("_")[-1]
    curve = rows(path / "pr.csv")
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for record, color in zip(rows(path / "summary.csv"), (BLUE, ORANGE, GREEN)):
        key = record["source"]
        values = [q for q in curve if q["source"] == key]
        recall, precision = [np.array([float(q[f]) for q in values]) for f in ("recall", "precision")]
        name = {"permatrack": "PermaTrack", "yolox": "YOLOX-S", "tiled": "YOLOX-S  /  tiled"}[key]
        if not values:
            continue
        ax.step(np.r_[0, recall], np.r_[precision[0], precision], where="pre", color=color, lw=2,
                label=f"{name}   AP50 {float(record['AP50']):.2f}")
        ax.scatter(float(record["recall"])/100, float(record["precision"])/100, s=55,
                   color=color, zorder=3, edgecolor="white")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0,1.01), ylim=(0,1.04))
    ax.set_title(f"KITTI Car   /   Sequence {seq}   /   IoU ≥ 0.50", loc="left", pad=15, weight="bold")
    ax.grid(color="#dce4eb")
    ax.legend(loc="lower left", frameon=False)
    fig.text(.12,.02,"Dots indicate score ≥ 0.50. Diagnostic AP uses available detections with score ≥ 0.10.",size=9,color=GRAY)
    fig.subplots_adjust(bottom=.17)
    fig.savefig(FIGS / f"precision_recall_{seq}.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.titlecolor": INK,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
    if (RES / "permatrack_val/summary.csv").is_file():
        chart()
    tracks = [OUTPUT / "runs/permatrack_val" / key / "data/0002.txt" for key in ("baseline", "both")]
    images = [DATA / "images/0002" / f"{t:06d}.png" for t in (128, 129, 130)]
    if all(p.is_file() for p in tracks + images):
        case()
    for data in RES.glob("detection_????/pr.csv"):
        pr_curve(data.parent)
