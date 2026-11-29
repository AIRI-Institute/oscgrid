"""Tests for the optional --split_mode recording (issue #15). Synthetic data only.

Run from the repository root:  python -m pytest tests -q
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

import splits  # noqa: E402
import train  # noqa: E402

PINNED = "4cbdf81f9a05f646b5e4ee508e273a7b8e92b056"
FEATURES = ["IA", "IC", "UA BB", "UB BB", "UC BB"]


def rid(i):
    return f"{i:032x}"


# Per file: list of (class, length). Same class repeats inside one file, which
# is what lets the legacy block split put one recording into several splits.
PATTERN = [(0, 90), (3, 64), (0, 70), (2, 50), (0, 45), (1, 40), (0, 10), (2, 33), (3, 40)]


def build_csv(path, layout, nan_rows=True, seed=0):
    """layout: list of (file_name, [(class, length), ...])."""
    rng = np.random.default_rng(seed)
    rows = []
    for fname, segs in layout:
        s = 0
        for cls, n in segs:
            for _ in range(n):
                rows.append({"sample": s, "file_name": fname,
                             "ML_1_1": float(cls == 1), "ML_2_1": float(cls == 2),
                             "ML_3_1": float(cls == 3)})
                s += 1
    df = pd.DataFrame(rows)
    for c in FEATURES:
        df[c] = rng.normal(size=len(df)).astype("float32")
    if nan_rows:  # rows missing an input must still be dropped as before
        df.loc[df.index[::97], "UB BB"] = np.nan
    df = df[["sample", "file_name"] + FEATURES + ["ML_1_1", "ML_2_1", "ML_3_1"]]
    df.to_csv(path, index=False)
    return path


def standard_layout(n_rec=16):
    layout = []
    for i in range(n_rec):
        segs = PATTERN[i % 3:] + PATTERN[: i % 3]
        layout.append((f"{rid(i)}_Bus 1", segs))
        if i % 2 == 0:  # second view of the same source recording
            layout.append((f"{rid(i)}_Bus 2", segs[::-1]))
    return layout


@pytest.fixture
def csv(tmp_path):
    return build_csv(tmp_path / "labeled.csv", standard_layout())


@pytest.fixture(scope="module")
def pinned_train(tmp_path_factory):
    try:
        src = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{PINNED}:validation/train.py"],
            check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        pytest.skip(f"pinned upstream train.py unavailable: {e}")
    path = tmp_path_factory.mktemp("pinned") / "pinned_train.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("pinned_train", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # models/ is importable via ROOT on sys.path
    return mod


def blocks_from_csv(path):
    """Independent re-derivation of eligible blocks (not using train.py)."""
    df = pd.read_csv(path).dropna(subset=FEATURES).reset_index(drop=True)
    df["target"] = np.select([df.ML_3_1 == 1, df.ML_2_1 == 1, df.ML_1_1 == 1], [3, 2, 1], 0)
    new = (df.file_name != df.file_name.shift()) | (df.target != df.target.shift())
    df["block_id"] = new.cumsum()
    b = df.groupby("block_id").agg(file_name=("file_name", "first"),
                                   target=("target", "first"),
                                   length=("block_id", "size"))
    return b[b.length >= train.FRAME_SIZE]


# --- legacy compatibility -------------------------------------------------

def test_default_is_identical_to_pinned_upstream(csv, pinned_train):
    old = pinned_train.load_data(str(csv))
    new_default = train.load_data(str(csv))
    new_block = train.load_data(str(csv), split_mode="block")
    for o, n1, n2 in zip(old, new_default, new_block):
        pd.testing.assert_frame_equal(o, n1)
        pd.testing.assert_frame_equal(o, n2)


def test_cli_defaults_preserve_legacy(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py"])
    a = train.parse_args()
    assert (a.split_mode, a.split_seed, a.require_class_coverage, a.split_report) == \
        ("block", train.SEED, False, None)


def test_fixture_reproduces_issue_in_block_mode(csv, tmp_path):
    rep = tmp_path / "block.json"
    train.load_data(str(csv), split_report=str(rep))
    r = json.loads(rep.read_text())
    assert r["split_mode"] == "block"
    assert not r["source_recording_disjoint"]  # the fixture is meaningful


def test_unknown_split_mode_rejected(csv):
    with pytest.raises(ValueError, match="Unknown split_mode"):
        train.load_data(str(csv), split_mode="file")


# --- recording mode -------------------------------------------------------

def test_recording_mode_is_disjoint_by_recording_and_file_name(csv, tmp_path):
    rep = tmp_path / "rec.json"
    out = train.load_data(str(csv), split_mode="recording", split_report=str(rep))
    blocks = blocks_from_csv(csv)
    fn = blocks.file_name
    rec = fn.str[:32]
    seen_fn, seen_rec = [], []
    for df in out:
        ids = sorted(set(df.block_id))
        assert set(ids) <= set(blocks.index)
        seen_fn.append(set(fn.loc[ids]))
        seen_rec.append(set(rec.loc[ids]))
    for i in range(3):
        for j in range(i + 1, 3):
            assert not seen_fn[i] & seen_fn[j]
            assert not seen_rec[i] & seen_rec[j]
    r = json.loads(rep.read_text())
    assert r["source_recording_disjoint"] and r["file_name_disjoint"]
    assert all(v == {"recordings": 0, "file_names": 0} for v in r["overlap"].values())
    # Bus 1 / Bus 2 of one recording always land together
    assert sum(r["partitions"][s]["recordings"] for s in splits.SPLITS) == rec.nunique()


def test_same_blocks_and_windows_as_legacy(csv, tmp_path):
    rep = tmp_path / "rec.json"
    legacy = pd.concat(train.load_data(str(csv)))
    grouped_parts = train.load_data(str(csv), split_mode="recording", split_report=str(rep))
    grouped = pd.concat(grouped_parts)

    def key(d):
        return d.groupby("block_id").agg(n=("target", "size"), t=("target", "first"))

    pd.testing.assert_frame_equal(key(legacy).sort_index(), key(grouped).sort_index())
    r = json.loads(rep.read_text())
    for name, part in zip(splits.SPLITS, grouped_parts):
        ds = train.CustomDataset(part, stride=10)
        assert len(ds) == r["partitions"][name]["windows"]
        bid = part["block_id"]
        for start in ds.indexes:
            w = bid.loc[start:start + train.FRAME_SIZE - 1]
            assert len(w) == train.FRAME_SIZE and w.nunique() == 1


def test_assignment_is_deterministic_and_order_independent(csv):
    b = blocks_from_csv(csv)
    a1, m1 = splits.recording_split(b, train.RATIOS, seed=7)
    a2, _ = splits.recording_split(b.sample(frac=1, random_state=1), train.RATIOS, seed=7)
    assert {k: set(v) for k, v in a1.items()} == {k: set(v) for k, v in a2.items()}
    assert (m1["seed"], m1["val_seed"]) == (7, 8)
    others = [splits.recording_split(b, train.RATIOS, seed=s)[0] for s in range(8, 14)]
    assert any(set(o["test"]) != set(a1["test"]) for o in others)


def test_group_counts_match_existing_grouped_experiment():
    # 451 source recordings -> 270/45/136 as in the prior grouped split;
    # guards against 0.1/0.7*315 = 45.000000000000009 rounding up to 46.
    assert splits._group_count(0.1 / 0.7, 315) == 45
    keys = [rid(i) for i in range(451)]
    b = pd.DataFrame({"file_name": keys, "target": 0, "length": 32})
    a, _ = splits.recording_split(b, train.RATIOS, seed=443)
    assert [len(a[s]) for s in ("train", "val", "test")] == [270, 45, 136]


def test_report_fractions_and_conservation(csv, tmp_path):
    rep = tmp_path / "rec.json"
    train.load_data(str(csv), split_mode="recording", split_report=str(rep))
    r = json.loads(rep.read_text())
    b = blocks_from_csv(csv)
    assert sum(r["partitions"][s]["rows"] for s in splits.SPLITS) == b.length.sum()
    assert r["unassigned_eligible_blocks"] == 0
    assert abs(sum(r["partitions"][s]["row_fraction"] for s in splits.SPLITS) - 1) < 1e-12
    assert abs(sum(r["partitions"][s]["recording_fraction"] for s in splits.SPLITS) - 1) < 1e-12


# --- constraints ----------------------------------------------------------

def rare_layout():
    layout = []
    for i in range(12):
        segs = [(0, 80), (2, 40), (0, 40), (3, 40)]
        if i < 2:  # class 1 exists in only two source recordings
            segs = segs + [(1, 64)]
        layout.append((f"{rid(i)}_Bus 1", segs))
    return layout


def test_impossible_coverage_fails_clearly_and_still_reports(tmp_path):
    csv = build_csv(tmp_path / "rare.csv", rare_layout())
    rep = tmp_path / "rare.json"
    with pytest.raises(splits.SplitConstraintError, match="fewer than 3 source recordings"):
        train.load_data(str(csv), split_mode="recording",
                        require_class_coverage=True, split_report=str(rep))
    r = json.loads(rep.read_text())
    assert r["status"] == "COVERAGE_UNMET"
    assert r["classes_in_fewer_recordings_than_splits"] == [1]


def test_unmet_coverage_without_requirement_removes_nothing(tmp_path):
    csv = build_csv(tmp_path / "rare.csv", rare_layout())
    rep = tmp_path / "rare.json"
    out = train.load_data(str(csv), split_mode="recording", split_report=str(rep))
    r = json.loads(rep.read_text())
    assert r["status"] == "COVERAGE_UNMET" and r["classes_missing"]
    b = blocks_from_csv(csv)
    got = pd.concat(out)
    assert len(got) == b.length.sum()
    assert (got.target == 1).sum() == b.loc[b.target == 1, "length"].sum()


def test_feasible_but_unmet_for_seed_is_reported_as_such(tmp_path):
    layout = [(f"{rid(i)}_Bus 1", [(0, 64), (2, 40)] + ([(3, 40)] if i < 3 else []))
              for i in range(14)]
    layout += [(f"{rid(i)}_Bus 1", [(1, 40)]) for i in (20, 21, 22)]
    b = blocks_from_csv(build_csv(tmp_path / "f.csv", layout, nan_rows=False))
    for seed in range(200):
        a, _ = splits.recording_split(b, train.RATIOS, seed=seed)
        r = splits.split_integrity_report(b, a, train.FRAME_SIZE, 10)
        if r["classes_missing"]:
            break
    else:
        pytest.fail("no seed with missing coverage found")
    with pytest.raises(splits.SplitConstraintError, match="Not satisfied for this seed"):
        splits.check_class_coverage(r, required=True)


def test_block_mode_coverage_check_is_opt_in(csv):
    train.load_data(str(csv), require_class_coverage=True)  # fully covered -> no error


def test_file_name_without_recording_id_is_an_error(tmp_path):
    csv = build_csv(tmp_path / "bad.csv", [("not-a-hash_Bus 1", PATTERN)] + standard_layout(6))
    with pytest.raises(ValueError, match="source-recording ID"):
        train.load_data(str(csv), split_mode="recording")
