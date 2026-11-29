"""Optional source-recording-grouped split for validation/train.py.

See https://github.com/AIRI-Institute/oscgrid/issues/15.

The default (legacy) split in train.py assigns contiguous (file_name, target)
blocks to train/val/test independently, so blocks from one original COMTRADE
recording can occur in several partitions. ``recording_split`` instead assigns
every *source recording* as a whole to exactly one partition.

Source-recording ID: the leading 32 lowercase hex characters of ``file_name``.
In OscGrid, one recording can appear under several file names (for example
``<id>_Bus 1`` and ``<id>_Bus 2``); grouping on the ID keeps all of them
together, which also guarantees that no ``file_name`` occurs in more than one
partition. A file name without such a prefix is an error (no silent fallback).

Nothing here alters blocks or windows: the same eligible blocks (and therefore
the same window boundaries) are used, only their partition changes. No class
is removed, re-weighted or balanced.
"""

import math

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

SPLITS = ("train", "val", "test")
RECORDING_ID_PATTERN = r"^([0-9a-f]{32})"


class SplitConstraintError(RuntimeError):
    """Raised when an explicitly required split constraint cannot be met."""


def recording_ids(file_names):
    """Map a pandas Series of file names to source-recording IDs."""
    ids = file_names.str.extract(RECORDING_ID_PATTERN, expand=False)
    if ids.isna().any():
        bad = sorted(set(file_names[ids.isna()]))[:5]
        raise ValueError(
            "Cannot derive a 32-hex source-recording ID from file_name(s): "
            f"{bad}"
        )
    return ids


def _group_count(fraction, n):
    # ceil() as in sklearn's ShuffleSplit, rounded first so that e.g.
    # 0.1 / 0.7 * 315 = 45.000000000000009 gives 45, not 46.
    return int(math.ceil(round(fraction * n, 9)))


def recording_split(blocks, ratios, seed, val_seed=None):
    """Assign whole source recordings to train/val/test.

    blocks: DataFrame indexed by block_id with a ``file_name`` column
        (eligible blocks only).
    ratios: {"train", "val", "test"} fractions; they are applied to the
        number of source recordings, not to rows. Actual row and class
        proportions are therefore reported, not guaranteed.
    seed: random_state of the test hold-out; val_seed (default seed + 1)
        is the random_state of the validation hold-out from the rest.
        Assignment depends only on the sorted set of recording IDs and
        the seeds, not on the row or block order.

    Returns ({split: [block_id, ...]}, meta).
    """
    if val_seed is None:
        val_seed = seed + 1
    rec = recording_ids(blocks["file_name"])
    keys = np.array(sorted(set(rec)), dtype=object)
    n = len(keys)
    n_test = _group_count(ratios["test"], n)
    n_trainval = n - n_test
    n_val = _group_count(ratios["val"] / (ratios["train"] + ratios["val"]), n_trainval)
    if n_test < 1 or n_val < 1 or n_trainval - n_val < 1:
        raise SplitConstraintError(
            f"{n} source recordings cannot be divided into non-empty "
            f"train/val/test partitions with ratios {ratios}"
        )
    idx = np.arange(n)
    trainval, test = next(
        GroupShuffleSplit(n_splits=1, test_size=n_test, random_state=seed)
        .split(idx, groups=keys)
    )
    train, val = next(
        GroupShuffleSplit(n_splits=1, test_size=n_val, random_state=val_seed)
        .split(trainval, groups=keys[trainval])
    )
    assigned = {
        "train": set(keys[trainval[train]]),
        "val": set(keys[trainval[val]]),
        "test": set(keys[test]),
    }
    split_of = {k: s for s, ks in assigned.items() for k in ks}
    split_blocks = {s: [] for s in SPLITS}
    for block_id, r in rec.items():
        split_blocks[split_of[r]].append(block_id)
    meta = {
        "split_mode": "recording",
        "group_key": "source_recording_id = first 32 hex chars of file_name",
        "seed": int(seed),
        "val_seed": int(val_seed),
        "requested_ratios_by_recording": dict(ratios),
    }
    return split_blocks, meta


def split_integrity_report(blocks, split_blocks, frame_size, stride, n_classes=4):
    """Machine-readable description of a train/val/test block assignment.

    Works for any assignment (legacy block mode included), so the two modes
    can be compared on the same fields.
    """
    rec = recording_ids(blocks["file_name"])
    split_of = {b: s for s, bs in split_blocks.items() for b in bs}
    assigned = blocks.index.isin(list(split_of))
    windows = blocks["length"].map(
        lambda L: len(range(0, int(L) - frame_size + 1, stride))
    )
    rep = {"partitions": {}, "overlap": {}, "classes_missing": [],
           "unassigned_eligible_blocks": int((~assigned).sum())}
    members = {}
    for s in SPLITS:
        ids = [b for b in split_blocks.get(s, [])]
        sub = blocks.loc[ids]
        members[s] = {"recordings": set(rec.loc[ids]),
                      "file_names": set(sub["file_name"])}
        per_class = []
        for k in range(n_classes):
            m = sub["target"] == k
            per_class.append({
                "class": k,
                "rows": int(sub.loc[m, "length"].sum()),
                "windows": int(windows.loc[ids][m].sum()),
                "blocks": int(m.sum()),
                "recordings": int(rec.loc[ids][m].nunique()),
            })
            if per_class[-1]["rows"] == 0:
                rep["classes_missing"].append({"split": s, "class": k})
        rep["partitions"][s] = {
            "blocks": len(ids),
            "rows": int(sub["length"].sum()),
            "windows": int(windows.loc[ids].sum()),
            "recordings": len(members[s]["recordings"]),
            "file_names": len(members[s]["file_names"]),
            "per_class": per_class,
        }
    tot_rows = sum(p["rows"] for p in rep["partitions"].values()) or 1
    tot_recs = len(set(rec)) or 1
    for s in SPLITS:
        p = rep["partitions"][s]
        p["row_fraction"] = p["rows"] / tot_rows
        p["recording_fraction"] = p["recordings"] / tot_recs
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        rep["overlap"][f"{a}_{b}"] = {
            "recordings": len(members[a]["recordings"] & members[b]["recordings"]),
            "file_names": len(members[a]["file_names"] & members[b]["file_names"]),
        }
    rep["recordings_per_class_corpus"] = [
        int(rec[blocks["target"] == k].nunique()) for k in range(n_classes)
    ]
    rep["source_recording_disjoint"] = all(
        v["recordings"] == 0 for v in rep["overlap"].values())
    rep["file_name_disjoint"] = all(
        v["file_names"] == 0 for v in rep["overlap"].values())
    rep["frame_size"], rep["stride"] = int(frame_size), int(stride)
    return rep


def check_class_coverage(report, required):
    """Record, and optionally enforce, that every class is in every split.

    Never drops or rebalances anything. With required=True, raises
    SplitConstraintError if any class is missing from any partition, and
    says whether the constraint is impossible for every seed (a class in
    fewer than three source recordings) or only unmet for this seed.
    """
    infeasible = [k for k, n in enumerate(report["recordings_per_class_corpus"])
                  if n < len(SPLITS)]
    report["class_coverage_required"] = bool(required)
    report["classes_in_fewer_recordings_than_splits"] = infeasible
    report["status"] = "OK" if not report["classes_missing"] else "COVERAGE_UNMET"
    if required and report["classes_missing"]:
        msg = (f"Class coverage required but missing (split, class): "
               f"{[(m['split'], m['class']) for m in report['classes_missing']]}.")
        missing = {m["class"] for m in report["classes_missing"]}
        impossible = sorted(missing & set(infeasible))
        if impossible:
            msg += (f" Classes {impossible} occur in fewer than {len(SPLITS)} "
                    "source recordings, so no recording-disjoint split can "
                    "cover them.")
        else:
            msg += (" Not satisfied for this seed; seeds are not changed "
                    "automatically.")
        raise SplitConstraintError(msg)
    return report
