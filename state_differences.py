"""Differences between states in each per-state measure, tested inside the primary model.

The state intercepts of the externalising model (state-specific slopes, centred covariates)
are each state's mean at the sample's mean externalising score and age. The omnibus test is a
participant-clustered Wald test that the seven intercepts are equal; pairwise contrasts use
the same covariance. Inference is by permutation of each participant's seven values among
states (within-participant exchangeability), refitting on every permutation; pairwise p values
are Benjamini-Hochberg corrected across the 21 pairs within each measure.

    python state_differences.py --analysis-dir <analysis_39_t0> --hmm-meg <HMM_MEG> \
        --out-dir <dir> [--predictor SDQ_externalising] [--n-permutations 10000] [--seed 0]
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_models import NSTATES, PER_STATE_METRICS, build_long_table  # noqa: E402

MS_PER_SAMPLE = 4.0  # 250 Hz


def cluster_cov(X, e, starts, bread):
    """Participant-clustered covariance with statsmodels' small-sample correction."""
    n, k = X.shape
    g = len(starts)
    scores = np.add.reduceat(X * e[:, None], starts, axis=0)
    c = g / (g - 1) * (n - 1) / (n - k)
    return c * bread @ (scores.T @ scores) @ bread


def statistics(y, X, pinv, bread, starts, idx):
    """Omnibus Wald statistic and pairwise t values for the seven state intercepts."""
    b = pinv @ y
    V = cluster_cov(X, y - X @ b, starts, bread)
    # Intercepts relative to state 1: 0 for state 1, the C(state)[T.k] coefficients otherwise.
    d = np.concatenate(([0.0], b[idx]))
    Vd = np.zeros((NSTATES, NSTATES))
    Vd[1:, 1:] = V[np.ix_(idx, idx)]
    wald = float(b[idx] @ np.linalg.solve(V[np.ix_(idx, idx)], b[idx]))
    pairs = []
    for i, j in itertools.combinations(range(NSTATES), 2):
        var = Vd[i, i] + Vd[j, j] - 2 * Vd[i, j]
        pairs.append((d[j] - d[i]) / np.sqrt(var))
    return wald, np.array(pairs), d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-dir", required=True, type=Path)
    ap.add_argument("--hmm-meg", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--predictor", default="SDQ_externalising")
    ap.add_argument("--n-permutations", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sys.path.insert(0, str(args.hmm_meg))
    import statsmodels.formula.api as smf
    from patsy import dmatrices
    from statsmodels.stats.multitest import multipletests

    long, _ = build_long_table(args.analysis_dir, ())
    long = long.sort_values(["subject_id", "state"]).reset_index(drop=True)
    sizes = long.groupby("subject_id", sort=False).size()
    if not (sizes == NSTATES).all():
        raise ValueError("every participant must contribute exactly seven rows")
    starts = np.arange(0, len(long), NSTATES)
    rng = np.random.default_rng(args.seed)
    pair_labels = [f"{i + 1}-{j + 1}" for i, j in itertools.combinations(range(NSTATES), 2)]

    omnibus, pairwise, descriptives = [], [], []
    for metric in PER_STATE_METRICS:
        rhs = (f"C(state) + C(state):center({args.predictor})"
               f" + center(age) + center(age):center({args.predictor}) + C(sex)")
        y_df, X_df = dmatrices(f"{metric} ~ {rhs}", long, return_type="dataframe")
        y, X = y_df.to_numpy().ravel(), X_df.to_numpy()
        idx = np.array([X_df.columns.get_loc(f"C(state)[T.{k}]") for k in range(2, NSTATES + 1)])
        bread = np.linalg.inv(X.T @ X)
        pinv = bread @ X.T

        wald, t_pairs, d = statistics(y, X, pinv, bread, starts, idx)
        ref = smf.ols(f"{metric} ~ {rhs}", long).fit(cov_type="cluster",
                                                     cov_kwds={"groups": long["subject_id"]})
        names = [f"C(state)[T.{k}]" for k in range(2, NSTATES + 1)]
        ref_wald = float(ref.wald_test(", ".join(f"{n} = 0" for n in names),
                                       scalar=True, use_f=False).statistic)
        if not np.isclose(wald, ref_wald, rtol=1e-8):
            raise RuntimeError(f"{metric}: Wald {wald} does not match statsmodels {ref_wald}")

        null_wald = np.empty(args.n_permutations)
        null_pairs = np.empty((args.n_permutations, len(pair_labels)))
        Y = y.reshape(-1, NSTATES)
        for p in range(args.n_permutations):
            order = np.argsort(rng.random(Y.shape), axis=1)
            y_perm = np.take_along_axis(Y, order, axis=1).ravel()
            null_wald[p], null_pairs[p], _ = statistics(y_perm, X, pinv, bread, starts, idx)

        p_omni = (np.sum(null_wald >= wald) + 1) / (args.n_permutations + 1)
        omnibus.append({"measure": metric, "wald_chi2": wald, "df": NSTATES - 1,
                        "perm_p": p_omni, "n_participants": len(starts)})
        p_pairs = (np.sum(np.abs(null_pairs) >= np.abs(t_pairs), axis=0) + 1) / (args.n_permutations + 1)
        reject, p_bh, _, _ = multipletests(p_pairs, alpha=0.05, method="fdr_bh")
        for lab, t, pp, pb, r in zip(pair_labels, t_pairs, p_pairs, p_bh, reject):
            i, j = (int(s) for s in lab.split("-"))
            pairwise.append({"measure": metric, "pair": lab, "difference": d[j - 1] - d[i - 1],
                             "t": t, "perm_p": pp, "bh_p": pb, "bh_significant": bool(r)})

        scale = MS_PER_SAMPLE if metric in ("lifetime_mean", "interval_mean") else 1.0
        stats = long.groupby("state")[metric].agg(["mean", "std", "min", "max"]) * scale
        for state, row in stats.iterrows():
            descriptives.append({"measure": metric, "state": state, **row.to_dict(),
                                 "unit": "ms" if scale != 1.0 else "raw"})
        print(f"{metric}: Wald chi2({NSTATES - 1}) = {wald:.2f}, permutation p = {p_omni:.4f}",
              flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(omnibus).to_csv(args.out_dir / "state_differences_omnibus.csv", index=False)
    pd.DataFrame(pairwise).to_csv(args.out_dir / "state_differences_pairwise.csv", index=False)
    pd.DataFrame(descriptives).to_csv(args.out_dir / "state_descriptives.csv", index=False)


if __name__ == "__main__":
    main()
