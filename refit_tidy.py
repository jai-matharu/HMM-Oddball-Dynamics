"""Step 12: choose the analysed refit and turn it into the tidy tables prepare_data.py reads.

1. Reads summary.mat of every K = 7 run in --refit-dir and picks the lowest final free energy
   (ties to the lower run), writing refit_selection.csv. Nothing else is looked at.
2. Renumbers the states of the chosen run by descending group-mean fractional occupancy.
3. Writes, in the formats of tidy_K7_2: xi_subject_level / xi_state_level /
   xi_transition_matrices (from Xi summed per participant, as transitions_from_xi.py does) and
   durations / vpath_subject_level / vpath_transition_matrices (by compute_durations.py on
   the renumbered Viterbi path); and the state maps (means, covariance diagonals) as an .npz.

    python refit_tidy.py --refit-dir <refit_single_envelope> --out-dir <tidy_refit> \
        --maps <state_maps_refit.npz>
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from transitions_from_xi import entropy_rate, stationary_distribution  # noqa: E402

K = 7


def read_summary(path: Path) -> dict:
    """MATLAB -v7.3 file: h5py returns arrays with their axes reversed."""
    out = {}
    with h5py.File(path, "r") as f:
        out["fe_final"] = float(np.array(f["fe_final"]).ravel()[0])
        out["cycles"] = int(np.array(f["cycles"]).ravel()[0])
        out["xi_sum"] = np.array(f["xi_sum"]).transpose(2, 1, 0)          # N x K x K
        out["vpath"] = np.array(f["vpath"]).ravel().astype(np.int16)
        out["means"] = np.array(f["means"]).T                             # K x ndim
        out["covs"] = np.array(f["covs"]).transpose(2, 1, 0)              # K x ndim x ndim
        out["Tsub"] = np.array(f["Tsub"]).ravel().astype(np.int64)
        out["ids"] = ["".join(chr(c) for c in np.array(f[ref]).ravel())
                      for ref in np.array(f["ids"]).ravel()]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--maps", required=True, type=Path)
    ap.add_argument("--fs", type=float, default=250.0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs = sorted(args.refit_dir.glob(f"K{K:02d}_run*/summary.mat"))
    fe = []
    for path in runs:
        run = int(path.parent.name.split("run")[1])
        with h5py.File(path, "r") as f:
            fe.append({"run": run, "fe_final": float(np.array(f["fe_final"]).ravel()[0]),
                       "cycles": int(np.array(f["cycles"]).ravel()[0])})
    selection = pd.DataFrame(fe).sort_values(["fe_final", "run"]).reset_index(drop=True)
    selection["analysed"] = selection.index == 0
    selection.to_csv(args.out_dir / "refit_selection.csv", index=False)
    chosen = int(selection.loc[0, "run"])
    print(selection.to_string(index=False))
    print(f"analysed solution: run {chosen}")

    s = read_summary(args.refit_dir / f"K{K:02d}_run{chosen}" / "summary.mat")
    ids, T = s["ids"], s["Tsub"]
    if s["vpath"].size != T.sum():
        raise ValueError("Viterbi path length does not match T")

    # Renumber states by descending group-mean stationary occupancy.
    P_old = s["xi_sum"] / s["xi_sum"].sum(axis=2, keepdims=True)
    mu_old = np.vstack([stationary_distribution(P) for P in P_old])
    order = np.argsort(-mu_old.mean(axis=0), kind="stable")             # new k -> old state
    new_label = np.empty(K, dtype=np.int16)
    new_label[order] = np.arange(1, K + 1)                               # old state -> new label
    pd.DataFrame({"new_state": np.arange(1, K + 1), "toolbox_state": order + 1,
                  "group_mean_FO": mu_old.mean(axis=0)[order]}).to_csv(
        args.out_dir / "state_order.csv", index=False)

    counts = s["xi_sum"][:, order][:, :, order]
    P = counts / counts.sum(axis=2, keepdims=True)
    mu = np.vstack([stationary_distribution(p) for p in P])
    rate = np.array([entropy_rate(P[i], mu[i]) for i in range(len(ids))])
    diag = np.diagonal(P, axis1=1, axis2=2)
    pd.DataFrame({"subject_id": ids, "T_samples": T, "entropy_rate": rate * args.fs,
                  "entropy_rate_per_sample": rate, "entropy_rate_times4": rate * 4.0,
                  "max_FO": mu.max(axis=1),
                  "switching_rate_markov": 1.0 - np.sum(mu * diag, axis=1)}
                 ).to_csv(args.out_dir / "xi_subject_level.csv", index=False)
    pd.DataFrame([{"subject_id": ids[i], "state": k + 1, "FO_stationary": mu[i, k]}
                  for i in range(len(ids)) for k in range(K)]
                 ).to_csv(args.out_dir / "xi_state_level.csv", index=False)
    pd.DataFrame([{"subject_id": ids[i], "from_state": a + 1, "to_state": b + 1,
                   "probability": P[i, a, b]}
                  for i in range(len(ids)) for a in range(K) for b in range(K)]
                 ).to_csv(args.out_dir / "xi_transition_matrices.csv", index=False)

    # Durations through the unchanged script, on the renumbered path.
    vpath = new_label[s["vpath"] - 1].astype(np.int8)
    vfile = args.out_dir / "_vpath_renumbered.mat"
    with h5py.File(vfile, "w") as f:
        f.create_dataset("vpath", data=vpath)
    pd.Series(T).to_csv(args.out_dir / "_T.csv", header=False, index=False)
    pd.Series(ids).to_csv(args.out_dir / "_IDs.csv", header=False, index=False)
    subprocess.run([sys.executable, "-I", str(HERE / "compute_durations.py"),
                    "--vpath", str(vfile), "--T", str(args.out_dir / "_T.csv"),
                    "--ids", str(args.out_dir / "_IDs.csv"), "--out-dir", str(args.out_dir),
                    "--threshold", "0", "--fs", str(args.fs)], check=True)

    means = s["means"][order]
    var = np.stack([np.diag(c) for c in s["covs"][order]])
    np.savez(args.maps, mean=means, var=var)
    print(f"wrote {args.maps}")


if __name__ == "__main__":
    main()
