"""Step 12 supplement: state maps of the K = 4-6 and 8-14 refits, drawn as Figure 2.

Each solution's states are matched one to one to the analysed K = 7 solution's (renumbered)
states by the Hungarian algorithm on the across-parcel correlation of relative amplitude
envelopes, exactly as refit_stability.py does. Rows are ordered by the analysed state they match;
states without a one-to-one partner follow in order of occupancy. A state whose matched
correlation is at least MATCH_R is labelled and coloured as that state; below it, or with no
partner, it is grey and labelled with its closest state. Thresholding and colour scaling follow
make_figures.figure2_state_maps: parcels are chosen on the spatial pattern (top and bottom 25%)
and coloured by the relative envelope, so the state's global level is kept.

    python refit_kseries_figures.py --refit-dir <refit_single_envelope> --tidy-dir <tidy_refit> \
        --parcellation <parcel38_volume.nii.gz> --output-dir <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refit_stability import group_fo, relative  # noqa: E402
from refit_tidy import read_summary  # noqa: E402

MATCH_R = 0.7          # display only
KEEP_FRACTION = 0.25   # as Figure 2
EDGE_FRACTION = 0.5


def draw(K, pattern, rel, fo, offsets, labels_note, colours, row_titles, parcellation, path, style):
    from matplotlib.colors import LinearSegmentedColormap
    from nilearn import datasets, image, surface
    from nilearn.plotting import plot_surf_stat_map
    import nibabel as nib

    cold_hot = LinearSegmentedColormap.from_list("cold_hot", [
        (0.00, "#33ffff"), (0.22, "#0099ff"), (0.47, "#000c7a"),
        (0.53, "#7a0000"), (0.78, "#ff6600"), (1.00, "#ffff33")])
    labels_img = nib.load(parcellation)
    labels = labels_img.get_fdata().astype(int)
    fsaverage = datasets.fetch_surf_fsaverage("fsaverage")
    background = {h: np.where(surface.load_surf_data(getattr(fsaverage, f"curv_{h}")) > 0,
                              0.35, 0.65) for h in ("left", "right")}
    views = [("left", "lateral"), ("left", "medial"), ("right", "medial"), ("right", "lateral")]

    style.apply_style()
    row_h = 2.43
    fig, axes = plt.subplots(K, 4, figsize=(13.0, row_h * K + 0.7),
                             subplot_kw={"projection": "3d"})
    scales = []
    for row in range(K):
        p = pattern[row]
        shown = np.zeros(38, dtype=bool)
        for sign in (1, -1):
            v = sign * p
            pos = np.flatnonzero(v > 0)
            if pos.size:
                n_keep = max(1, int(round(KEEP_FRACTION * pos.size)))
                shown[pos[np.argsort(-v[pos])[:n_keep]]] = True
        r_ = rel[row]
        threshold = EDGE_FRACTION * float(np.abs(r_[shown]).min())
        vol = np.zeros(labels.shape)
        for parcel in range(1, 39):
            if shown[parcel - 1]:
                vol[labels == parcel] = r_[parcel - 1]
        img = image.smooth_img(nib.Nifti1Image(vol, labels_img.affine), 4)
        surf = {h: surface.vol_to_surf(img, getattr(fsaverage, f"pial_{h}"),
                                       inner_mesh=getattr(fsaverage, f"white_{h}"),
                                       interpolation="linear") for h in ("left", "right")}
        scale = float(np.abs(r_).max())
        scales.append(scale)
        for c, (h, view) in enumerate(views):
            plot_surf_stat_map(getattr(fsaverage, f"infl_{h}"), surf[h], hemi=h, view=view,
                               bg_map=background[h], cmap=cold_hot, vmin=-scale, vmax=scale,
                               threshold=threshold, colorbar=False, bg_on_data=False,
                               axes=axes[row, c], figure=fig)
            axes[row, c].set_title("")
            if row == 0:
                axes[row, c].set_title(f"{h.capitalize()} {view}", fontsize=12,
                                       fontweight="bold", pad=0)
        axes[row, 0].text2D(-0.17, 0.5, row_titles[row], transform=axes[row, 0].transAxes,
                            rotation=90, ha="center", va="center", fontsize=13,
                            fontweight="bold", color=colours[row])
        axes[row, 0].text2D(-0.04, 0.5,
                            f"FO {fo[row]:.3f}\noffset {offsets[row]:+.2f} SD\n{labels_note[row]}",
                            transform=axes[row, 0].transAxes, rotation=90, ha="center",
                            va="center", fontsize=8, color=style.TEXT_MUTED)
    for ax in axes.ravel():
        ax.set_facecolor("none")
        ax.patch.set_visible(False)
    total_h = row_h * K + 0.7
    fig.subplots_adjust(left=0.11, right=0.88, top=1 - 0.75 / total_h, bottom=0.015,
                        wspace=-0.10, hspace=-0.30)
    for row in range(K):
        box = axes[row, 3].get_position()
        cax = fig.add_axes([0.90, box.y0 + 0.30 * box.height, 0.010, 0.40 * box.height])
        norm = plt.Normalize(vmin=-scales[row], vmax=scales[row])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cold_hot), cax=cax)
        cb.set_ticks([-scales[row], 0.0, scales[row]])
        cb.set_ticklabels([f"{-scales[row]:.2f}", "0", f"{scales[row]:+.2f}"])
        cb.ax.tick_params(labelsize=8, length=2)
        cb.outline.set_visible(False)
    fig.text(0.965, 0.5, "Amplitude envelope relative to average (SD)", rotation=90, ha="center",
             va="center", fontsize=11, fontweight="bold")
    fig.suptitle(f"K = {K}", fontsize=16, fontweight="bold", y=1 - 0.12 / total_h)
    for ax in axes.ravel():
        for coll in ax.collections:
            coll.set_rasterized(True)
    fig.set_dpi(300)
    style.save_figure(fig, path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit-dir", required=True, type=Path)
    ap.add_argument("--tidy-dir", required=True, type=Path)
    ap.add_argument("--parcellation", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--hmm-meg", default="/home/nz01/Github/HMM_MEG")
    ap.add_argument("--only", type=int, nargs="*", help="draw only these K")
    args = ap.parse_args()
    sys.path.insert(0, args.hmm_meg)
    from analysis.viz import style
    import pandas as pd

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(args.tidy_dir / "refit_selection.csv")
    chosen = int(sel.loc[sel.analysed, "run"].iloc[0])
    order = pd.read_csv(args.tidy_dir / "state_order.csv")["toolbox_state"].to_numpy() - 1
    ref_path = args.refit_dir / f"K07_run{chosen}" / "summary.mat"
    ref_rel = relative(read_summary(ref_path)["means"], group_fo(ref_path))[order]
    palette = style.state_palette(7)

    for path in sorted(args.refit_dir.glob("K*_run1/summary.mat")):
        s = read_summary(path)
        K = s["means"].shape[0]
        if K == 7 or (args.only and K not in args.only):
            continue
        fo = group_fo(path)
        rel = relative(s["means"], fo)
        offsets = rel.mean(1)
        pattern = rel - offsets[:, None]
        r = np.corrcoef(ref_rel, rel)[:7, 7:]                          # 7 x K
        ri, ci = linear_sum_assignment(-r)
        partner = {c: (a, r[a, c]) for a, c in zip(ri, ci)}             # solution state -> ref
        rows = [c for a, c in sorted(zip(ri, ci))]
        rows += [c for c in np.argsort(-fo) if c not in partner]
        titles, notes, colours = [], [], []
        for c in rows:
            if c in partner and partner[c][1] >= MATCH_R:
                a, rr = partner[c]
                titles.append(f"State {a + 1}")
                notes.append(f"r = {rr:.2f}")
                colours.append(palette[a])
            else:
                if c in partner:
                    a, rr = partner[c]
                else:
                    a = int(np.argmax(r[:, c]))
                    rr = r[a, c]
                titles.append("Unmatched")
                notes.append(f"closest: State {a + 1}, r = {rr:.2f}")
                colours.append(style.TEXT_MUTED)
        draw(K, pattern[rows], rel[rows], fo[rows], offsets[rows], notes, colours, titles,
             args.parcellation, args.output_dir / f"figure_S7_model_order_K{K:02d}", style)
        print(f"K = {K} drawn", flush=True)


if __name__ == "__main__":
    main()
