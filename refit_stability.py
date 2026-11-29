"""Step 12: how consistently the analysed refit's states recur in the other refits.

For every other solution in --refit-dir (the five other K = 7 runs, and the K = 4-14 series
once fitted), states are matched one to one to the analysed solution's (renumbered) states by
the Hungarian algorithm on the correlation, across the 38 parcels, of the relative amplitude
envelopes (each state's mean minus the occupancy-weighted mean of all states). For the K = 7
runs the time overlap is also given: the percentage of each analysed state's samples that fall
in a single state of the other run, from the two Viterbi paths.

    python refit_stability.py --refit-dir <refit_single_envelope> --tidy-dir <tidy_refit> \
        --out-dir <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refit_tidy import read_summary  # noqa: E402


def relative(means: np.ndarray, fo: np.ndarray) -> np.ndarray:
    return means - np.average(means, axis=0, weights=fo)


def group_fo(path: Path) -> np.ndarray:
    import h5py
    with h5py.File(path, "r") as f:
        return np.array(f["fo"]).T.mean(axis=0)                        # participants x K


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit-dir", required=True, type=Path)
    ap.add_argument("--tidy-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sel = pd.read_csv(args.tidy_dir / "refit_selection.csv")
    chosen = int(sel.loc[sel.analysed, "run"].iloc[0])
    order = pd.read_csv(args.tidy_dir / "state_order.csv")["toolbox_state"].to_numpy() - 1
    ref_path = args.refit_dir / f"K07_run{chosen}" / "summary.mat"
    ref = read_summary(ref_path)
    ref_rel = relative(ref["means"], group_fo(ref_path))[order]
    new_label = np.empty(7, dtype=int)
    new_label[order] = np.arange(7)
    ref_v = new_label[ref["vpath"] - 1]

    match_rows, overlap_rows, fe_rows = [], [], []
    for path in sorted(args.refit_dir.glob("K*_run*/summary.mat")):
        name = path.parent.name
        if name == f"K07_run{chosen}":
            continue
        s = read_summary(path)
        k = s["means"].shape[0]
        rel = relative(s["means"], group_fo(path))
        r = np.corrcoef(ref_rel, rel)[:7, 7:]                            # 7 x k
        rows, cols = linear_sum_assignment(-r)
        best = np.full(7, np.nan)
        best[rows] = r[rows, cols]
        fe_rows.append({"solution": name, "K": k, "fe_final": s["fe_final"],
                        "cycles": s["cycles"]})
        for state in range(7):
            match_rows.append({"solution": name, "K": k, "state": state + 1,
                               "matched_r": best[state]})
        if k == 7:
            v = s["vpath"] - 1
            for state in range(7):
                mask = ref_v == state
                share = np.bincount(v[mask], minlength=7) / mask.sum()
                overlap_rows.append({"solution": name, "state": state + 1,
                                     "largest_share_pct": 100 * share.max()})
    pd.DataFrame(fe_rows).to_csv(args.out_dir / "refit_stability_fe.csv", index=False)
    pd.DataFrame(match_rows).to_csv(args.out_dir / "refit_stability_match.csv", index=False)
    pd.DataFrame(overlap_rows).to_csv(args.out_dir / "refit_stability_overlap.csv", index=False)
    print(pd.DataFrame(match_rows).pivot(index="state", columns="solution",
                                         values="matched_r").round(2).to_string())


if __name__ == "__main__":
    main()
