"""Supplementary figure: normal quantile-quantile plots of the externalising model residuals.

Refits the five models of run_diagnostics.py (four state-measure models, one entropy-rate model),
checks the residuals against the saved residuals_<predictor>.npz, and plots each model's
standardised residuals against normal quantiles. State-measure points are coloured by state.

    python qq_figure.py --analysis-dir <analysis_39_refit> --models-dir <models_39_refit> \
        --hmm-meg <HMM_MEG> --output-dir <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from scipy import stats  # noqa: E402

MODELS = [("FO", "Fractional occupancy"), ("transition_into_sum", "Transitions into state"),
          ("interval_mean", "Interval"), ("lifetime_mean", "Lifetime"),
          ("entropy_rate", "Entropy rate")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-dir", required=True, type=Path)
    ap.add_argument("--models-dir", required=True, type=Path)
    ap.add_argument("--hmm-meg", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--predictor", default="SDQ_externalising")
    args = ap.parse_args()
    sys.path.insert(0, str(args.hmm_meg))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from analysis.viz import style
    from run_models import build_long_table

    pred = args.predictor
    long, subject = build_long_table(args.analysis_dir, ())
    saved = np.load(args.models_dir / f"residuals_{pred}.npz")
    style.apply_style()
    palette = style.state_palette(7)
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 8.6))
    axes = axes.ravel()
    for i, (metric, title) in enumerate(MODELS):
        if metric == "entropy_rate":
            fit = smf.ols(f"entropy_rate ~ center({pred}) * center(age) + C(sex)", subject).fit()
            states = None
        else:
            fit = smf.ols(f"{metric} ~ C(state) + C(state):center({pred}) + center(age) "
                          f"+ center(age):center({pred}) + C(sex)", long).fit()
            states = long["state"].to_numpy()
        res = fit.resid.to_numpy()
        assert np.allclose(res, saved[metric]), metric
        z = (res - res.mean()) / res.std(ddof=1)
        order = np.argsort(z)
        n = z.size
        theo = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))   # Blom positions
        ax = axes[i]
        lim = max(np.abs(theo).max(), np.abs(z).max()) * 1.05
        ax.plot([-lim, lim], [-lim, lim], color="#AAAAAA", ls="--", lw=0.7, alpha=0.8, zorder=1)
        if states is None:
            ax.scatter(theo, z[order], s=22, color="#333333", edgecolor="white", lw=0.4, zorder=2)
        else:
            ax.scatter(theo, z[order], s=18, c=[palette[s - 1] for s in states[order]],
                       edgecolor="white", lw=0.3, zorder=2)
        W, p = stats.shapiro(res)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.text(0.04, 0.96, f"n = {n}\nW = {W:.3f}", transform=ax.transAxes, va="top",
                fontsize=11, color=style.TEXT_SECONDARY)
        ax.set_xlabel("Normal quantile", fontsize=12, fontweight="bold")
        ax.set_ylabel("Standardised residual", fontsize=12, fontweight="bold")
        ax.set_xlim(-3.3, 3.3)
        ax.set_ylim(min(-3.3, z.min() * 1.08), max(3.3, z.max() * 1.08))
        ax.text(-0.14, 1.06, "ABCDE"[i], transform=ax.transAxes, fontsize=16,
                fontweight="bold", va="bottom")
        print(f"{metric}: n = {n}, W = {W:.3f}, p = {p:.2e}, max |z| = {np.abs(z).max():.2f}")
    axes[5].axis("off")
    handles = [plt.Line2D([], [], marker="o", ls="", color=palette[s], markersize=8,
                          label=f"State {s + 1}") for s in range(7)]
    axes[5].legend(handles=handles, loc="center", frameon=False, fontsize=11,
                   title="Panels A–D", title_fontsize=11)
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    style.save_figure(fig, args.output_dir / "figure_S8_residual_qq")
    plt.close(fig)


if __name__ == "__main__":
    main()
