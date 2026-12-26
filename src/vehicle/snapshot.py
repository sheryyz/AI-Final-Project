"""Copy only the nine validated pairs of YOLOX-S predictions and their provenance."""
import argparse
from hashlib import sha256
import shutil

from .full_detection import DIRECTORY, cached, paths_for
from .kitti import OUTPUT, lengths

SNAPSHOT = OUTPUT / "predictions"


def transfer(action):
    seqs = lengths()
    src, dst = ((DIRECTORY, SNAPSHOT) if action == "export" else (SNAPSHOT, DIRECTORY))
    files = [p.relative_to(DIRECTORY) for seq in seqs
             for p in (*paths_for(seq), DIRECTORY / f"{seq}.json")]
    if action == "export":
        validate(seqs)
    for name in files:
        a, b = src / name, dst / name
        if not a.is_file():
            raise FileNotFoundError(a)
        if action == "restore" and b.exists() and sha256(a.read_bytes()).digest() != sha256(b.read_bytes()).digest():
            raise ValueError(f"Different local data at {b}. Keep your run and use full --reuse, "
                             "or replay in a clean checkout.")
    for name in files:
        a, b = src / name, dst / name
        b.parent.mkdir(parents=True, exist_ok=True)
        if action == "export" or not b.exists():
            shutil.copyfile(a, b)
    validate(seqs)
    print(f"{action}: verified {len(seqs)} pairs, {sum(seqs.values())} frames")


def validate(seqs):
    engines = {cached(s, n) for s, n in seqs.items()}
    if None in engines or len(engines) != 1:
        raise ValueError("Incomplete or mixed full-validation cache")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "restore"))
    transfer(parser.parse_args().action)
