"""Fixed KITTI Car strata. Labels refer to the GT observation in this frame."""
from itertools import product
from math import isfinite


OCCLUSIONS = ("ALL", "0", "1", "2")
HEIGHTS = ("ALL", "small", "medium", "large")
GROUPS = tuple(product(OCCLUSIONS, HEIGHTS))


def groups(occlusion: int, height: float):
    """Return the total, both margins and joint cell. Height is original y2-y1."""
    if occlusion not in (0, 1, 2):
        raise ValueError("Exclude unlabelled occlusion levels before grouping")
    if not isfinite(height) or height <= 0:
        raise ValueError("Expected a positive finite box height")
    size = "small" if height < 40 else "medium" if height < 80 else "large"
    level = str(int(occlusion))
    return (("ALL", "ALL"), (level, "ALL"), ("ALL", size), (level, size))
