"""Data-driven plots for Figures 1–7 in the current manuscript."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde


STYLE = {
    "font.family": "Liberation Sans", "font.size": 8.5,
    "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.dpi": 120,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#dce2e6", "grid.linewidth": 0.55,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.facecolor": "white",
}
FINAL = "CR-TS-MLP-B (final)"
CR = "CR-TS-MLP"
GC = "GC (Yu et al. 2022)"
BLUE, ORANGE, PURPLE, GREEN = "#2269a3", "#bc5c2c", "#6951a4", "#22785e"
SUBSETS = (("Fitting", "fit"), ("Validation", "V_rec"), ("Test", "test"))
FEATURE_LABELS = {
    "x_HBA": "HBA mole fraction",
    "MW_HBA": "HBA molar mass",
    "hbd_TopoPSA(NO)": "TopoPSA(NO), HBD",
    "gcA_nr_00": "−CH₃ count, HBA",
    "hbd_ATSC1c": "ATSC1c, HBD",
    "hbd_ATSC1m": "ATSC1m, HBD",
    "gcA_nr_20": ">N<+/>N− count, HBA",
    "gcD_nr_02": ">CH− count, HBD",
    "hbd_ATSC0c": "ATSC0c, HBD",
    "hba_SMR_VSA1": "SMR_VSA1, HBA",
}
GROUP_LABELS = {
    "HBD Mordred descriptors": "HBD descriptors",
    "HBA Mordred descriptors": "HBA descriptors",
    "Composition (x_HBA, x_HBD jointly)": "Composition",
    "DES class indicators": "DES type",
}


def class_distribution(records):
    types = ("I", "II", "III", "IV", "V")
    colors = ("#355c7d", "#2a9d8f", "#e9a03b", "#7a5195", "#4c956c")
    counts = records.Type.value_counts().reindex(types, fill_value=0)
    with mpl.rc_context({"font.family": "DejaVu Serif", "axes.titlesize": 9.5,
                         "font.size": 8, "axes.labelsize": 9, "axes.linewidth": 0.75}):
        fig, axes = plt.subplots(2, 3, figsize=(4401 / 600, 2778 / 600))
        fig.subplots_adjust(left=.075, right=.987, bottom=.103, top=.941, wspace=.30, hspace=.42)
        a, *density_axes = axes.ravel()
        bars = a.bar(types, counts, color=colors, width=.72)
        a.set_yscale("log")
        a.set_ylim(.7, 4300)
        a.set_xticks(range(len(types)), [f"Type {t}" for t in types],
                     rotation=35, ha="right", rotation_mode="anchor")
        a.set_title("DES class distribution")
        a.set_ylabel("Sample count (log scale)")
        a.grid(axis="y", which="both", color="#dddddd")
        for count, bar in zip(counts, bars):
            percentage = 100 * count / len(records)
            a.text(bar.get_x() + bar.get_width() / 2, count * 1.2,
                   f"{count:,}\n({percentage:.{2 if percentage < .1 else 1}f}%)",
                   ha="center", va="bottom", fontsize=7.5)
        bins = np.arange(0, 12.1, .55)
        grid = np.linspace(0, 11.6, 400)
        for i, (axis, des_type, color) in enumerate(zip(density_axes, types, colors)):
            log_eta = np.log(records.loc[records.Type.eq(des_type), "eta_exp"].to_numpy())
            if len(log_eta) == 1:
                axis.axvline(log_eta[0], color=color, lw=2.2)
                axis.text(log_eta[0] - .13, .28, "single observation",
                          rotation=90, ha="right", va="center", color=color, fontsize=7.5)
            elif len(log_eta) > 1:
                axis.hist(log_eta, bins=bins, density=True, alpha=.44,
                          color=color, edgecolor="white", lw=.3)
                axis.plot(grid, gaussian_kde(log_eta)(grid), color=color, lw=1.8)
            axis.set(xlim=(0, 11.6), ylim=(0, .38),
                     xticks=(2.5, 5, 7.5, 10), yticks=(0, .1, .2, .3))
            axis.set_title(f"Type {des_type}  n = {len(log_eta):,}")
            axis.grid(axis="y", color="#dddddd")
            if i in (0, 2):
                axis.set_ylabel("Density")
            else:
                axis.tick_params(labelleft=False)
            if i >= 2:
                axis.set_xlabel("ln(η / mPa·s)")
        for label, axis in zip("abcdef", axes.ravel()):
            axis.text(-.16, 1.02, f"({label})", fontweight="bold", fontsize=9.4,
                      transform=axis.transAxes)
    return fig


def parity(predictions):
    fig, axes = plt.subplots(2, 3, figsize=(6.36, 4.48), sharex=True, layout="constrained")
    for j, (title, subset) in enumerate(SUBSETS):
        samples = predictions.loc[predictions.subset.eq(subset)]
        a, b = axes[:, j]
        for model, color in [(GC, ORANGE), (FINAL, BLUE)]:
            a.scatter(samples.eta_exp, samples[f"eta[{model}]"], s=5, c=color, alpha=.53, lw=0)
            b.scatter(samples.eta_exp, samples[f"RD%[{model}]"], s=4, c=color, alpha=.5, lw=0)
        a.plot([1, 1e5], [1, 1e5], color="#222222", lw=.75)
        a.set(xscale="log", yscale="log", xlim=(1, 1.05e5), ylim=(1, 1.05e5))
        a.set_yticks([1, 1e2, 1e4])
        a.set_title(f"({'abc'[j]}) {title} (n = {len(samples):,})", loc="left")
        final_ard = samples[f"RD%[{FINAL}]"].abs().mean()
        gc_ard = samples[f"RD%[{GC}]"].abs().mean()
        a.text(.025, .965, f"Final {final_ard:.2f}%\nGC {gc_ard:.2f}%",
               transform=a.transAxes, ha="left", va="top", fontsize=8)
        b.axhline(0, color="#333333", lw=.75)
        b.set(xscale="log", ylim=(-102, 102), yticks=[-100, 0, 100], xticks=[1, 1e2, 1e4])
        b.set_title(f"({'def'[j]}) Signed deviation", loc="left")
        for axis in (a, b):
            axis.grid(True, which="major")
            if j:
                axis.tick_params(labelleft=False)
    axes[0, 0].set_ylabel("Calculated viscosity (mPa·s)")
    axes[1, 0].set_ylabel("Relative deviation (%)")
    fig.supxlabel("Experimental viscosity (mPa·s)", fontsize=9)
    legend = [Line2D([], [], marker="o", lw=0, color=BLUE, label="CR-TS-MLP-B"),
              Line2D([], [], marker="o", lw=0, color=ORANGE, label="GC")]
    fig.legend(handles=legend, loc="outside upper center", ncol=2)
    return fig


def error_distribution(bands, frequency):
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.36, 4.95), layout="constrained")
    x = np.arange(len(bands))
    models = ((FINAL, BLUE, "CR-TS-MLP-B"), (CR, PURPLE, "CR-TS-MLP"), (GC, ORANGE, "GC"))
    for offset, (model, color, label) in zip((-1, 0, 1), models):
        a.bar(x + offset * .248, bands[model], .23, color=color, label=label)
    labels = ("≤10", "10–100", "100–1,000", ">1,000")
    a.set_xticks(x, [f"{lab}\n(n = {n})" for lab, n in zip(labels, bands.N)])
    a.set(ylabel="AARD (%)", xlabel="Experimental viscosity (mPa·s)")
    a.set_title("(a) AARD by experimental viscosity", loc="left")
    a.grid(axis="y")
    a.legend(loc="upper left", ncol=3)
    a.set_ylim(0, bands[[FINAL, CR, GC]].max().max() * 1.33)
    x = np.arange(len(frequency))
    b.bar(x - .18, frequency[FINAL], .34, color=BLUE)
    b.bar(x + .18, frequency[GC], .34, color=ORANGE)
    b.set_xticks(x, ("<5", "5–10", "10–20", "20–30", "30–50", "≥50"))
    b.set(ylabel="Test samples (%)", xlabel="Absolute relative deviation (%)")
    b.set_title("(b) Distribution of sample-level errors", loc="left")
    b.grid(axis="y")
    return fig


def evidential_parity(predictions):
    fig, axes = plt.subplots(2, 3, figsize=(6.36, 4.65), layout="constrained")
    lo, hi = np.quantile(predictions.EDL_epistemic_var, [.01, .99])
    norm = LogNorm(lo, hi)
    limits = np.array([0, 12])
    for j, (title, subset) in enumerate(SUBSETS):
        samples = predictions.loc[predictions.subset.eq(subset)]
        a, b = axes[:, j]
        points = a.scatter(np.log(samples.eta_exp), np.log(samples["eta[EDL]"]), s=5,
                           c=samples.EDL_epistemic_var, cmap="viridis", norm=norm, lw=0)
        a.plot(limits, limits, color="#222222", lw=.75)
        for offset in np.log([.9, 1.1]):
            a.plot(limits, limits + offset, color="#404040", ls="--", lw=.65)
        a.set(xlim=(0, 12), ylim=(0, 12), xticks=(0, 4, 8, 12), yticks=(0, 4, 8, 12))
        a.set_title(f"({'abc'[j]}) {title}", loc="left")
        ard = samples["RD%[EDL]"].abs()
        b.hist(np.minimum(ard, 60), bins=np.arange(0, 64, 4), color=PURPLE, edgecolor="white")
        b.axvline(ard.mean(), color="#161616", lw=.75, ls="--")
        b.axvline(ard.median(), color="#555555", lw=.75, ls=":")
        b.set(xticks=[0, 20, 40, 60], xlim=(0, 61))
        b.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        b.set_title(f"({'def'[j]}) AARD {ard.mean():.2f}%", loc="left")
        a.grid(True)
        b.grid(axis="y")
        if j == 0:
            a.set_ylabel("Predicted ln(η / mPa·s)")
            b.set_ylabel("Sample count")
        else:
            a.tick_params(labelleft=False)
        if j == 1:
            a.set_xlabel("Experimental ln(η / mPa·s)")
            b.set_xlabel("ARD (%), last bin includes ≥60%")
    bar = fig.colorbar(points, ax=axes[0, :], location="right", shrink=.98, pad=.015)
    bar.ax.tick_params(labelsize=8)
    bar.set_label("Epistemic component [ln(η / mPa·s)]²", fontsize=8)
    return fig


def input_labels(top):
    return [FEATURE_LABELS.get(row.feature, row.display) for row in top.itertuples()]


def attribution_summary(top, groups):
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.36, 6.28), layout="constrained")
    values = top.mean_abs_shap.to_numpy()
    y = np.arange(len(values))
    a.barh(y, values, color=BLUE, height=.65)
    a.set_yticks(y, input_labels(top))
    a.invert_yaxis()
    a.set(xlim=(0, .52), xlabel="Mean absolute attribution on ln viscosity")
    for i, value in enumerate(values):
        a.text(value + .009, i, f"{value:.3f}", va="center", fontsize=8.2)
    a.set_title("(a) Ten leading non-temperature inputs", loc="left")
    a.grid(axis="x")
    y = np.arange(len(groups))
    b.barh(y, groups.mean_abs_group_shap, color=GREEN, height=.6, label="Mean absolute group sum")
    b.scatter(groups.sum_of_member_mean_abs, y, color="#161616", s=13, zorder=3,
              label="Sum of individual magnitudes")
    b.set_yticks(y, [f"{GROUP_LABELS.get(group, group)} ({n})"
                     for group, n in zip(groups.group, groups.n_inputs)])
    b.invert_yaxis()
    b.set(xlim=(0, 1.46), xlabel="Attribution magnitude on ln viscosity")
    b.legend(loc="lower right")
    b.set_title("(b) Attributions aggregated by input group", loc="left")
    b.grid(axis="x")
    return fig


def attribution_swarm(top, features, attribution, raw_inputs):
    rng = np.random.default_rng(42)
    fig, a = plt.subplots(figsize=(6.36, 3.85), layout="constrained")
    for i, name in enumerate(top.feature):
        j = features.index(name)
        values = attribution[:, j]
        raw = raw_inputs[:, j]
        v0, v1 = np.nanquantile(raw, [.05, .95])
        colors = np.clip((raw - v0) / (v1 - v0 or 1), 0, 1)
        bins = np.digitize(values, np.linspace(values.min(), values.max(), 55))
        offsets = np.zeros(len(values))
        for bin_id in np.unique(bins):
            indices = np.flatnonzero(bins == bin_id)
            ranks = np.arange(len(indices)) - (len(indices) - 1) / 2
            offsets[indices] = .34 * rng.permutation(ranks) / max(5, np.abs(ranks).max())
        a.scatter(values, i + offsets, c=colors, cmap="coolwarm", vmin=0, vmax=1, s=6,
                  lw=0, alpha=.70)
    a.axvline(0, color="#444444", lw=.8)
    a.set_yticks(np.arange(len(top)), input_labels(top))
    a.invert_yaxis()
    a.set(xlabel="Signed attribution on ln viscosity")
    a.grid(axis="x")
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap="coolwarm"),
                       ax=a, fraction=.04, pad=.025, ticks=[0, 1])
    bar.ax.set_yticklabels(["Low", "High"])
    bar.set_label("Input value")
    return fig


def grouped_generalization(scores, novelty):
    fig = plt.figure(figsize=(6.36, 4.8), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    a, b, c = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    x = np.arange(5)
    columns = ["mixture", "pair", "HBA", "HBD", "Ref"]
    models = (("ts_final", "TS-MLP", BLUE), ("cr_final", "CR-TS-MLP", PURPLE),
              ("cat_final", "CatBoost", GREEN))
    for offset, (index, model, color) in zip((-1, 0, 1), models):
        a.bar(x + offset * .25, scores.loc[index, columns], .23, color=color, label=model)
        b.bar(x + offset * .25, scores.loc[index, [f"{key} median" for key in columns]], .23, color=color)
    for axis in (a, b):
        axis.set_xticks(x, ["Mix.", "Pair", "HBA", "HBD", "Source"])
        axis.grid(axis="y")
    a.set(yscale="log", ylabel="AARD (%)")
    b.set_ylabel("Median ARD (%)")
    a.set_title("(a) Group-held-out AARD", loc="left")
    b.set_title("(b) Group-held-out median", loc="left")
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles=handles, labels=labels, loc="outside upper center", ncol=3)
    x = np.arange(len(novelty))
    c.bar(x - .17, novelty[FINAL], .32, color=BLUE, label="CR-TS-MLP-B")
    c.bar(x + .17, novelty[GC], .32, color=ORANGE, label="GC")
    novelty_labels = {
        "seen_mixture": "Known mixture",
        "new_comp": "Known pair, new composition",
        "known_parts": "New pair, known components",
        "new_component": "New component",
    }
    c.set_xticks(x, [f"{novelty_labels[row.group]}\n(n = {row.N})" for row in novelty.itertuples()])
    c.set_ylabel("AARD (%)")
    c.set_title("(c) Test partition by chemical overlap", loc="left")
    c.grid(axis="y")
    c.legend(loc="upper left", ncol=2)
    return fig


def graphical_abstract(n_test, final_aard, gc_aard, coverage95):
    fig, a = plt.subplots(figsize=(3.25, 1.75))
    fig.subplots_adjust(0, 0, 1, 1)
    a.set(xlim=(0, 1), ylim=(0, 1))
    a.axis("off")
    a.add_patch(FancyBboxPatch((.025, .055), .95, .895,
                               boxstyle="round,pad=0.012,rounding_size=.023",
                               edgecolor="#bfcfda", facecolor="#f7fafc", linewidth=.8))
    a.text(.075, .849, "Viscosity prediction for deep eutectic solvents",
           size=8.3, weight="bold", color="#16354a")
    a.text(.075, .729, f"{n_test} benchmark measurements, mainly known mixtures",
           size=7.3, color="#3a5060")
    for label, value, y, color in [("CR-TS-MLP-B", final_aard, .555, BLUE),
                                   ("Group contribution", gc_aard, .405, ORANGE)]:
        width = value / max(10, final_aard, gc_aard) * .40
        a.text(.075, y, label, size=7.4, va="center", color="#16354a")
        a.barh(y, width, left=.455, height=.065, color=color)
        a.text(.48 + width, y, f"{value:.2f}%", size=7.4, va="center", weight="bold", color="#16354a")
    a.text(.455, .303, "Average absolute relative deviation", size=6.3, color="#3a5060")
    a.hlines(.249, .075, .925, color="#bfcfda", linewidth=.6)
    a.text(.075, .151, f"Nominal 95% intervals covered {100 * coverage95:.1f}% of measurements.",
           size=7.1, color="#16354a")
    return fig
