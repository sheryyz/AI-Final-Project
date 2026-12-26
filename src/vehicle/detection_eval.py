"""Car-only detection diagnostic. AP50 here is not KITTI Object AP_R40."""
import argparse
import numpy as np

from .experiment import write_table
from .kitti import DATA, OUTPUT, lengths, load_detections


def annotations_with_attributes(seq, count):
    """Keep every positive's occlusion and original height in the same GT order."""
    gt = [[[], [], []] for _ in range(count)]
    attributes = [[] for _ in range(count)]
    for row in (DATA / "gt/label_02" / f"{seq}.txt").read_text().splitlines():
        t, _, cls, trunc, occ, _, *rest = row.split()
        if cls not in ("Car", "Van", "DontCare"):
            continue
        frame = int(t)
        coords = [float(x) for x in rest[:4]]
        if cls == "DontCare":
            group = 2
        elif cls == "Van" or float(trunc) > 0 or int(occ) > 2:
            group = 1
        else:
            group = 0
            attributes[frame].append((int(occ), coords[3] - coords[1]))
        gt[frame][group].append(coords)
    boxes = [[np.asarray(group).reshape(-1, 4) for group in entry] for entry in gt]
    return boxes, attributes


def annotations(seq, count):
    return annotations_with_attributes(seq, count)[0]


def overlap(box, others, ioa=False):
    wh = np.minimum(box[2:4], others[:, 2:]) - np.maximum(box[:2], others[:, :2])
    intersection = np.maximum(0, wh).prod(axis=1)
    denom = np.prod(box[2:4] - box[:2])
    if not ioa:
        denom = denom + (others[:, 2:] - others[:, :2]).prod(axis=1) - intersection
    return intersection / np.maximum(denom, 1e-9)


def match_boxes(pred, gt, floor=0.10):
    """Match once per frame, without splitting candidates or GT into strata.

    Returns scored events for PR and one aligned array per frame of matched
    confidence for each positive GT (-inf if missed). FPs have no GT stratum.
    """
    if len(pred) != len(gt):
        raise ValueError("Frame counts do not match")
    matched = [np.full(len(g[0]), -np.inf) for g in gt]
    points = []
    for t, boxes in enumerate(pred):
        positive, ignored, regions = gt[t]
        candidates = (row for row in boxes if float(row[4]) >= floor)
        for box in sorted(candidates, key=lambda row: -float(row[4])):
            sims = overlap(box, positive)
            sims[np.isfinite(matched[t])] = -1
            if len(sims) and sims.max() >= 0.5:
                matched[t][sims.argmax()] = box[4]
                points.append((float(box[4]), 1))
            elif (box[3] - box[1] > 25 and not (overlap(box, ignored) >= 0.5).any()
                  and not (overlap(box, regions, ioa=True) > 0.5).any()):
                points.append((float(box[4]), 0))
    return points, matched


def summarize_matches(points, total, floor=0.10, operating=0.50):
    """Rank all non-ignored events together, including across sequences."""
    if not total:
        raise ValueError("No eligible Car ground truth")
    ranked = sorted(points, key=lambda point: -point[0])
    conf, hits = np.asarray(ranked, dtype=float).reshape(-1, 2).T
    # Collapse equal-score detections to a single operating point.
    end = np.flatnonzero(np.diff(conf, append=-1))
    recall = hits.cumsum()[end] / total
    precision = hits.cumsum()[end] / (end + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = np.sum(np.diff(recall, prepend=0) * envelope)
    tp = int(hits[conf >= operating].sum())
    fp = int((conf >= operating).sum()) - tp
    metrics = dict(gt=total, tp=tp, fp=fp, fn=total-tp, score_floor=floor,
                   threshold=operating, precision=round(100*tp/max(tp+fp, 1), 4),
                   recall=round(100*tp/total, 4), AP50=round(100*ap, 4))
    return metrics, list(zip(conf[end], precision, recall))


def evaluate_boxes(pred, gt, floor=0.10, operating=0.50):
    """Greedy score-ordered 1:1 matches. Return interpolated AP and PR curve."""
    points, matched = match_boxes(pred, gt, floor)
    return summarize_matches(points, sum(map(len, matched)), floor, operating)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", default="0002")
    args = parser.parse_args()
    count = lengths()[args.seq]
    gt = annotations(args.seq, count)
    rows, curve = [], []
    sources = ["permatrack", "yolox"]
    if (DATA / "detections/tiled" / f"{args.seq}.npz").is_file():
        sources.append("tiled")
    for source in sources:
        dets = load_detections(source, args.seq, count)
        metrics, pr = evaluate_boxes(dets, gt)
        rows.append(dict(source=source, sequence=args.seq, frames=count, **metrics))
        for score, p, r in pr:
            curve.append(dict(source=source, score=round(float(score), 6),
                              precision=round(p, 6), recall=round(r, 6)))
        print(source, metrics)
    folder = OUTPUT / "results" / ("detection_" + args.seq)
    write_table(folder / "summary.csv", rows)
    if curve:
        write_table(folder / "pr.csv", curve)


if __name__ == "__main__":
    main()
