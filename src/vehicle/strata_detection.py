"""Evaluate KITTI Car detection and recall by GT occlusion and pixel height.

python -m vehicle.strata_detection
python -m vehicle.strata_detection --seq 0002 0014  # writes to .cache only
"""
import argparse
from collections import Counter

from .detection_eval import annotations_with_attributes, match_boxes, summarize_matches
from .experiment import write_table
from .kitti import ROOT, OUTPUT, lengths, load_detections
from .strata import GROUPS, groups

SOURCES = ("permatrack", "yolox", "tiled")
FLOOR = 0.10
OPERATING = 0.50
ALL = ("ALL", "ALL")


def group_counts(attributes, matched, operating=OPERATING):
    """Group true positives and misses after full-frame matching, never FPs."""
    total, true = Counter(), Counter()
    for labels, scores in zip(attributes, matched, strict=True):
        for (occ, height), score in zip(labels, scores, strict=True):
            keys = groups(occ, height)
            total.update(keys)
            if score >= operating:
                true.update(keys)
    return total, true


def group_rows(source, seq, total, true):
    for key in GROUPS:
        gt, tp = total[key], true[key]
        yield dict(source=source, sequence=seq, occlusion=key[0], height=key[1],
                   gt=gt, tp=tp, fn=gt-tp, recall=round(100*tp/gt, 4) if gt else "")


def paired_rows(seqs, data, matches):
    """For each *same* positive, did tiling recover a miss or lose a hit?"""
    overall = {key: Counter() for key in GROUPS}
    for seq in (*seqs, "COMBINED_SEQ"):
        if seq == "COMBINED_SEQ":
            counts = overall
        else:
            counts = {key: Counter() for key in GROUPS}
            for labels, left, right in zip(data[seq][1], matches["yolox", seq],
                                           matches["tiled", seq], strict=True):
                for (occ, height), a, b in zip(labels, left, right, strict=True):
                    category = ("neither", "recovered", "lost", "both")[
                        2 * int(a >= OPERATING) + int(b >= OPERATING)]
                    for key in groups(occ, height):
                        counts[key][category] += 1
            for key in GROUPS:
                overall[key].update(counts[key])
        for (occ, height), c in counts.items():
            yield dict(sequence=seq, occlusion=occ, height=height, gt=c.total(),
                       both=c["both"], recovered=c["recovered"], lost=c["lost"],
                       neither=c["neither"], net=c["recovered"]-c["lost"])


def evaluate(seqs, output, *, full=True):
    """Pool scored events across sequences for AP and pool GT counts for recall."""
    data = {seq: annotations_with_attributes(seq, n) for seq, n in seqs.items()}
    summary, per_seq, curves, strata = [], [], [], []
    matches = {}
    for source in SOURCES:
        pooled, totals, positives = [], Counter(), Counter()
        for seq in (*seqs, "COMBINED_SEQ"):
            combined = seq == "COMBINED_SEQ"
            if combined:
                n = sum(seqs.values())
                points, total, true = pooled, totals, positives
            else:
                n = seqs[seq]
                gt, labels = data[seq]
                # The full run uses a separate, uniform engine for all sequences.
                # Debug subsets replay the original OpenCV CPU detections.
                detections = load_detections(source, seq, n, full=full)
                points, matched = match_boxes(detections, gt, FLOOR)
                if source != "permatrack":
                    matches[source, seq] = matched
                total, true = group_counts(labels, matched)
                pooled.extend(points)
                totals.update(total)
                positives.update(true)
            metrics, pr = summarize_matches(points, total[ALL], FLOOR, OPERATING)
            if metrics["tp"] != true[ALL]:
                raise ValueError(f"{source}/{seq}: matched TP and stratum counts disagree")
            row = dict(source=source, sequence=seq, frames=n, **metrics)
            (summary if combined else per_seq).append(row)
            strata.extend(group_rows(source, seq, total, true))
            # Keep the actual score of each operating point, even for close ties.
            curves.extend(dict(source=source, sequence=seq, score=float(score),
                               precision=float(p), recall=float(r)) for score, p, r in pr)
            if combined:
                print(source, seq, metrics)
    folder = output / "detection_val"
    write_table(folder / "summary.csv", summary)
    write_table(folder / "sequences.csv", per_seq)
    if curves:
        write_table(folder / "pr.csv", curves)
    else:
        (folder / "pr.csv").write_text("source,sequence,score,precision,recall\n",
                                      encoding="utf-8")
    write_table(output / "strata" / "detection.csv", strata)
    write_table(output / "strata" / "paired.csv", list(paired_rows(seqs, data, matches)))
    print(f"Saved detection and stratum tables under {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", nargs="+", help="Debug on selected val sequences; write under .cache")
    args = parser.parse_args()
    seqs = lengths()
    output = OUTPUT / "results"
    if args.seq:
        if set(args.seq) - seqs.keys():
            parser.error("Sequence not in KITTI validation split")
        seqs = {seq: n for seq, n in seqs.items() if seq in args.seq}
        output = ROOT / ".cache" / ("detection_" + "-".join(seqs))
    evaluate(seqs, output, full=not args.seq)


if __name__ == "__main__":
    main()
