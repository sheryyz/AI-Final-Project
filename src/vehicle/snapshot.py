"""Copy reproducible prediction snapshots between the checkout and local caches."""
import argparse
from hashlib import sha256
import json
import shutil

from .full_detection import DIRECTORY, cached, paths_for
from . import dev_detection
from .kitti import OUTPUT, lengths

SNAPSHOT = OUTPUT / "predictions"


def development(action):
    """Tiled only, no validation IDs. Never replace differing local predictions."""
    seqs = lengths(dev_detection.SPLIT)
    if len(seqs) != 12 or seqs.keys() & lengths().keys():
        raise ValueError("Expected twelve disjoint development sequences")
    files = [p for s in seqs for p in dev_detection.paths_for(s)]
    target = SNAPSHOT / "reconnect_dev"
    if action == "export-dev":
        check_dev(seqs)
    pairs = []
    for local in files:
        saved = target / local.name
        a, b = (local, saved) if action == "export-dev" else (saved, local)
        if not a.is_file():
            raise FileNotFoundError(a)
        if action == "restore-dev" and b.exists():
            same = (json.loads(a.read_bytes()) == json.loads(b.read_bytes())
                    if a.suffix == ".json" else a.read_bytes() == b.read_bytes())
            if not same:
                raise ValueError(f"Different predictions at {b}, keeping your run")
        pairs.append((a, b))
    for a, b in pairs:
        b.parent.mkdir(exist_ok=True, parents=True)
        if action == "export-dev" or not b.exists():
            shutil.copyfile(a, b)
    if action == "restore-dev":
        check_dev(seqs)
    print(f"{action}: verified {len(seqs)} tiled sequences, {sum(seqs.values())} frames")


def check_dev(seqs):
    if len({dev_detection.verify(s, n) for s, n in seqs.items()}) != 1:
        raise ValueError("Mixed development backends")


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
    parser.add_argument("action", choices=("export", "restore", "export-dev", "restore-dev"))
    action = parser.parse_args().action
    if action.endswith("-dev"):
        development(action)
    else:
        transfer(action)
