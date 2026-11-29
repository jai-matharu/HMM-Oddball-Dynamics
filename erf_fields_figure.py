"""Figure 6: the evoked fields themselves, in physical units.

A: global field power (root mean square across the 102 magnetometers) of the grand-average
   response to each stimulus type, with the latencies mapped in B marked.
B: grand-average magnetometer field (fT) for each stimulus type at six latencies, each map the
   mean over 20 ms centred on the latency, on one colour scale.
C: the difference field in each of the five response windows (mean over the window's
   samples), with the window's cluster sensors marked. Gradiometer pairs are combined by root
   mean square, so those maps are unsigned (fT/mm).

Reads the same inputs as erf_figure.py (erf_averages_fT.npz and the 11d cluster outputs).

    python erf_fields_figure.py --erf-dir <oddball_erf/fT> --hmm-meg <HMM_MEG> --output-dir figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

CONDITIONS = ("Standard", "Deviant1", "Deviant2")
LABEL = {"Standard": "Standard", "Deviant1": "Deviant 1", "Deviant2": "Deviant 2"}
SHORT = {"Standard": "S", "Deviant1": "D1", "Deviant2": "D2"}
LATENCIES_MS = (100, 250, 400, 550, 650, 750)
HALF_WIDTH_MS = 10


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--erf-dir", type=Path, required=True)
    p.add_argument("--hmm-meg", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("figures"))
    p.add_argument("--stem", default="figure_6_evoked_fields")
    args = p.parse_args()
    sys.path.insert(0, str(args.hmm_meg))
    from analysis.viz import style

    style.apply_style()
    averages = np.load(args.erf_dir / "erf_averages_fT.npz", allow_pickle=False)
    clusters = np.load(args.erf_dir / "erf_clusters.npz", allow_pickle=False)
    tests = pd.read_csv(args.erf_dir / "erf_cluster_tests.csv")
    table = pd.read_csv(args.erf_dir / "erf_clusters.csv")

    subjects_all = [str(s) for s in averages["subject_id"]]
    subjects = [str(s) for s in clusters["subject_id"]]
    keep = np.array([subjects_all.index(s) for s in subjects])
    conditions = [str(c) for c in averages["condition"]]
    data = averages["corrected"][keep]                      # subj x cond x chan x time
    time_ms = 1000 * averages["time"]
    post_idx = np.flatnonzero(np.isin(np.round(averages["time"], 6),
                                      np.round(clusters["time"], 6)))
    labels = [str(label) for label in averages["channel_label"]]
    kinds = ["mag" if str(t) == "MEGMAG" else "grad" for t in averages["channel_type"]]

    # Channel order of the cluster masks follows the adjacency template, as in erf_figure.py.
    info_plain = mne.create_info(labels, 250.0, kinds)
    orders = {}
    for key in ("mag", "grad"):
        _, names = mne.channels.find_ch_adjacency(info_plain, key)
        orders[key] = [str(name) for name in names]
    layout = mne.channels.read_layout("Vectorview-mag")
    lay_names = [name.replace(" ", "") for name in layout.names]
    mag_names = orders["mag"]
    centres = layout.pos[:, :2] + layout.pos[:, 2:] / 2
    mag_pos = np.array([centres[lay_names.index(name)] for name in mag_names])
    mag_pos = mag_pos - mag_pos.mean(axis=0)
    mag_pos = mag_pos / np.abs(mag_pos).max() * 0.085
    mag_idx = [labels.index(n) for n in mag_names]

    grand = data.mean(axis=0)                               # cond x chan x time
    mags = {c: grand[conditions.index(c)][mag_idx] for c in CONDITIONS}   # chan x time, fT

    windows = []
    for test in tests.loc[tests.smallest_p_BH < 0.05].itertuples():
        masks = clusters[f"mask_{test.channel_type}_{test.contrast}"]
        rows = table.loc[(table.channel_type == test.channel_type)
                         & (table.contrast == test.contrast)
                         & table.surviving].sort_values("p").reset_index(drop=True)
        for i, mask in enumerate(masks):
            windows.append(dict(channel_type=test.channel_type, contrast=test.contrast,
                                mask=mask, row=rows.iloc[i]))
    order = ["Standard-Deviant1", "Standard-Deviant2", "Deviant1-Deviant2"]
    windows.sort(key=lambda w: (["mag", "grad"].index(w["channel_type"]),
                                order.index(w["contrast"]), w["row"].sign != "positive"))

    colours = {"Standard": style.COLORS["blue"], "Deviant1": style.COLORS["orange"],
               "Deviant2": style.COLORS["vermillion"]}
    topo_kw = dict(show=False, sphere=0.095, contours=0, sensors=False)
    mark_kw = dict(marker="o", markersize=3.0, markerfacecolor="black", markeredgecolor="black")

    fig = plt.figure(figsize=(14.0, 14.0))
    outer = GridSpec(3, 1, figure=fig, height_ratios=[1.0, 2.35, 1.05], hspace=0.32)

    # A: global field power.
    ax = fig.add_subplot(outer[0])
    window_start = min(w["row"].start_ms for w in windows)
    window_end = max(w["row"].end_ms for w in windows)
    ax.axvspan(window_start, window_end, color=style.NEUTRAL_GREY, alpha=0.25, linewidth=0,
               zorder=0)
    for c in CONDITIONS:
        gfp = np.sqrt(np.mean(mags[c] ** 2, axis=0))
        ax.plot(time_ms, gfp, color=colours[c], linewidth=1.8, label=LABEL[c], zorder=3)
    style.reference_line(ax, 0, axis="x")
    for lat in LATENCIES_MS:
        ax.axvline(lat, color=style.TEXT_MUTED, linewidth=0.8, linestyle=":", zorder=1)
    ax.set_xlim(time_ms[0], time_ms[-1])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Time from stimulus onset (ms)")
    ax.set_ylabel("Global field power (fT)")
    handles = [Line2D([], [], color=colours[c], linewidth=2.5, label=LABEL[c]) for c in CONDITIONS]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=style.NEUTRAL_GREY, alpha=0.4,
                                 label=f"Response windows ({window_start:.0f}–{window_end:.0f} ms)"))
    handles.append(Line2D([], [], color=style.TEXT_MUTED, linewidth=0.8, linestyle=":",
                          label="Latencies mapped in B"))
    ax.legend(handles=handles, loc="upper left", ncol=1, fontsize=11)
    ax.text(-0.085, 1.04, "A", transform=ax.transAxes, fontsize=16, fontweight="bold")

    # B: field maps per condition and latency, one colour scale.
    cols = len(LATENCIES_MS)
    gb = GridSpecFromSubplotSpec(len(CONDITIONS), cols + 1, subplot_spec=outer[1],
                                 width_ratios=[1.0] * cols + [0.08], wspace=0.08, hspace=0.12)
    maps = {}
    for c in CONDITIONS:
        for lat in LATENCIES_MS:
            sel = np.abs(time_ms - lat) <= HALF_WIDTH_MS
            maps[c, lat] = mags[c][:, sel].mean(axis=1)
    limit = float(np.percentile(np.abs(np.concatenate(list(maps.values()))), 99))
    for r, c in enumerate(CONDITIONS):
        for k, lat in enumerate(LATENCIES_MS):
            topo = fig.add_subplot(gb[r, k])
            im, _ = mne.viz.plot_topomap(maps[c, lat], mag_pos, axes=topo,
                                         cmap=style.DIVERGING_CMAP, vlim=(-limit, limit),
                                         **topo_kw)
            if r == 0:
                topo.set_title(f"{lat} ms", fontsize=13, fontweight="bold")
            if k == 0:
                topo.text(-0.18, 0.5, LABEL[c], transform=topo.transAxes, rotation=90,
                          ha="center", va="center", fontsize=13, fontweight="bold",
                          color=colours[c])
            if r == 0 and k == 0:
                topo.text(-0.45, 1.18, "B", transform=topo.transAxes, fontsize=16,
                          fontweight="bold")
    cax = fig.add_subplot(gb[:, cols])
    bar = fig.colorbar(im, cax=cax)
    bar.set_label("Magnetic field (fT)", fontsize=12)
    bar.ax.tick_params(labelsize=10)

    # C: difference field in each response window.
    gc = GridSpecFromSubplotSpec(1, len(windows), subplot_spec=outer[2], wspace=0.35)
    for k, w in enumerate(windows):
        key = w["channel_type"]
        names = orders[key]
        idx = [labels.index(n) for n in names]
        first, second = w["contrast"].split("-")
        samples = post_idx[np.flatnonzero(w["mask"].any(axis=1))]
        sensors = np.flatnonzero(w["mask"].any(axis=0))
        diff = (data[:, conditions.index(first)][:, idx][:, :, samples]
                - data[:, conditions.index(second)][:, idx][:, :, samples]).mean(axis=(0, 2))
        topo = fig.add_subplot(gc[0, k])
        if key == "mag":
            marked = np.zeros(len(mag_names), dtype=bool)
            marked[sensors] = True
            lim = float(np.abs(diff).max())
            im, _ = mne.viz.plot_topomap(diff, mag_pos, axes=topo, cmap=style.DIVERGING_CMAP,
                                         vlim=(-lim, lim), mask=marked, mask_params=mark_kw,
                                         **topo_kw)
            unit = "fT"
        else:
            in_cluster = np.zeros(len(names), dtype=bool)
            in_cluster[sensors] = True
            values, marked = np.zeros(len(mag_names)), np.zeros(len(mag_names), dtype=bool)
            for j, mag in enumerate(mag_names):
                pair = [names.index(mag[:-1] + s) for s in ("2", "3")]
                values[j] = np.sqrt(np.mean(diff[pair] ** 2))
                marked[j] = in_cluster[pair].any()
            im, _ = mne.viz.plot_topomap(values, mag_pos, axes=topo, cmap=style.SEQUENTIAL_CMAP,
                                         vlim=(0, float(values.max())), mask=marked,
                                         mask_params=mark_kw, **topo_kw)
            unit = "fT/mm"
        sign = "" if key == "mag" else (" (+)" if w["row"].sign == "positive" else " (−)")
        kind = "Mag" if key == "mag" else "Grad"
        topo.set_title(f"{kind}: {SHORT[first]} − {SHORT[second]}{sign}\n"
                       f"{w['row'].start_ms:.0f}–{w['row'].end_ms:.0f} ms", fontsize=12)
        bar = fig.colorbar(im, ax=topo, fraction=0.046, pad=0.04, shrink=0.8)
        bar.set_label(unit, fontsize=11)
        bar.ax.tick_params(labelsize=9)
        if k == 0:
            topo.text(-0.35, 1.32, "C", transform=topo.transAxes, fontsize=16,
                      fontweight="bold")

    for path in style.save_figure(fig, args.output_dir / args.stem):
        print(path)


if __name__ == "__main__":
    main()
