"""Render the current manuscript, supporting information and graphical abstract.

Use the saved predictions, result tables and benchmark records. Running this
script does not require retraining. With no figure IDs, render the entire set.
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import manuscript_figures as paper


ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "Results"
DEFAULT_FIGURES = ROOT / "Figures"
FD = DEFAULT_FIGURES
FINAL, GC, TS, CR = "CR-TS-MLP-B (final)", "GC (Yu et al. 2022)", "TS-MLP", "CR-TS-MLP"
C_FIN, C_GC, C_TS, C_CR, C_CAT, NEU = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eda100", "#a9a8a2"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SUPPLEMENT_STYLE = {"font.size": 12, "axes.titlesize": 12.5, "axes.labelsize": 12.5, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
                     "legend.fontsize": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "legend.frameon": False, "font.family": "DejaVu Sans"}
NUM = {}


def note(key, fig_value, table_value): NUM[key] = dict(figure=float(np.round(fig_value, 2)), table=float(table_value))


def save(figure, name, dpi=300, tight=True):
    bbox = "tight" if tight else None
    figure.savefig(FD / f"{name}.png", dpi=dpi, bbox_inches=bbox)
    figure.savefig(FD / f"{name}.pdf", bbox_inches=bbox)
    plt.close(figure)
    print(f"  {name}")


per = pd.read_csv(f"{R}/test/per_record_predictions.csv"); M = pd.read_csv(f"{R}/test/metrics_all_models.csv")
met = lambda s, m, k="AARD": float(M[(M.set == s) & (M.model == m)][k].iloc[0])
SUBS = [("Fitting subset", "fit", per.subset == "fit"), ("Validation subset (V_rec)", "V_rec", per.subset == "V_rec"), ("Test partition (complete)", "test_complete_743", per.subset == "test")]
ard = lambda d, m: d[f"RD%[{m}]"].abs()
FIGS = {}


def fig(f): FIGS[f.__name__] = f; return f


@fig
def Fig1():
    records = pd.read_csv(ROOT / "Dataset" / "records.csv", usecols=["Type", "eta_exp"])
    save(paper.class_distribution(records), "Fig1_DES_class_distribution", dpi=600, tight=False)


@fig
def Fig2():
    for _, split, mask in SUBS:
        note(f"Fig2 {split} final", ard(per[mask], FINAL).mean(), met(split, FINAL))
        note(f"Fig2 {split} GC", ard(per[mask], GC).mean(), met(split, GC))
    save(paper.parity(per), "Fig2_parity_and_relative_deviation", dpi=405, tight=False)


@fig
def Fig3():
    bands = pd.read_csv(R / "test" / "test_by_viscosity_range.csv")
    freq = pd.read_csv(R / "test" / "test_ARD_distribution.csv", index_col=0)
    save(paper.error_distribution(bands, freq), "Fig3_AARD_by_range_and_RD_distribution",
         dpi=405, tight=False)


@fig
def Fig4():
    for _, split, mask in SUBS:
        note(f"Fig4 {split} EDL", ard(per[mask], "EDL").mean(), met(split, "EDL"))
    save(paper.evidential_parity(per), "Fig4_EDL_parity_and_error_distribution",
         dpi=405, tight=False)


def leading_non_temperature_inputs():
    importance = pd.read_csv(R / "shap" / "table6_shap.csv")
    return importance.loc[importance.feature.ne("T_K")]


@fig
def Fig5():
    groups = pd.read_csv(R / "shap" / "grouped_attributions.csv")
    figure = paper.attribution_summary(leading_non_temperature_inputs(), groups)
    save(figure, "Fig5_SHAP_top10_and_grouped", dpi=405, tight=False)


@fig
def Fig6():
    with np.load(R / "shap" / "shap_values.npz", allow_pickle=True) as explanations:
        figure = paper.attribution_swarm(leading_non_temperature_inputs(),
                                         list(explanations["features"]),
                                         explanations["shap"], explanations["X_raw"])
    save(figure, "Fig6_SHAP_summary_beeswarm", dpi=405, tight=False)


@fig
def Fig7():
    scores = pd.read_csv(R / "grouped_cv" / "grouped_cv_summary.csv").set_index("name")
    novelty = pd.read_csv(R / "test" / "test_by_novelty.csv")
    save(paper.grouped_generalization(scores, novelty), "Fig7_grouped_validation_and_novelty",
         dpi=405, tight=False)


@fig
def GraphicalAbstract():
    intervals = pd.read_csv(R / "test" / "uncertainty_metrics.csv")
    whole = "test_complete_743"
    row = intervals.loc[(intervals.set == whole) & (intervals.model == FINAL)
                        & (intervals.stratum == "all")].iloc[0]
    figure = paper.graphical_abstract(int(row.N), met(whole, FINAL), met(whole, GC), row.cov95)
    save(figure, "Graphical_abstract", dpi=405, tight=False)


@fig
def FigS1():
    f, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for a, (n, lab) in zip(ax, [("TS-MLP", "(a) TS-MLP"), ("CR-TS-MLP", "(b) CR-TS-MLP"), ("EDL", "(c) EDL")]):
        lc = pd.read_csv(f"{R}/validation/learning_curve_{n}_member0.csv")
        a.plot(lc.epoch, lc.fit_AARD, color=C_CR, lw=1.3, label="Fitting subset"); a.plot(lc.epoch, lc.val_AARD, color=C_TS, lw=1.3, label="V_rec")
        h = lc[lc.epoch > lc.epoch.max() // 2]; be = h.val_J.idxmin(); a.scatter(lc.epoch[be], lc.val_AARD[be], color=INK, s=22, zorder=4, label=f"checkpoint (epoch {int(lc.epoch[be])})")
        a.set_yscale("log"); a.set_xlabel("Epoch"); a.set_ylabel("AARD on η / %"); a.legend(); a.set_title(f"{lab}, member 0", loc="left")
    f.tight_layout(); save(f, "FigS1_training_curves")


@fig
def FigS2():
    order = ["RandomForest", "XGBoost", "CatBoost", "Plain-MLP", "EDL", "Hetero-ensemble", "Temperature correlation (per mixture)", CR, TS, GC, "CR-TS-MLP-B, memory = fit only (sensitivity)", FINAL]
    lab = {"Temperature correlation (per mixture)": "Per-mixture T-correlation*", "CR-TS-MLP-B, memory = fit only (sensitivity)": "CR-TS-MLP-B (fit only)",
           GC: "GC model (Yu et al.)", FINAL: "CR-TS-MLP-B (final)", "Hetero-ensemble": "Heteroscedastic ensemble", "RandomForest": "Random Forest", "Plain-MLP": "Plain MLP"}
    f, ax = plt.subplots(1, 2, figsize=(17, 6.4), sharey=True)
    for a, s, t in zip(ax, ["test_complete_743", "test_retained_737"], ["(a) Complete test set (743 samples)", "(b) Sensitivity subset (737 samples)"]):
        T = M[M.set == s].set_index("model"); o = [m for m in order if m in T.index]; yy = np.arange(len(o))
        a.barh(yy, [T.loc[m, "AARD"] for m in o], color=[{FINAL: C_FIN, GC: C_GC}.get(m, NEU) for m in o], height=0.62, edgecolor="white")
        for i, m in enumerate(o):
            v = T.loc[m, "AARD"]; note(f"FigS2 {s} {m}", v, v); a.text(v + 0.3, i, f"{v:.2f}%  (max {T.loc[m, 'MaxARD']:.0f}%)" + ("" if T.loc[m, "coverage"] > 0.999 else f"  [{100 * T.loc[m, 'coverage']:.0f}% of samples]"), va="center", fontsize=10.5)
        a.set_yticks(yy, [lab.get(m, m) for m in o]); a.set_xlabel("Test AARD on η / %"); a.grid(axis="y", visible=False); a.set_xlim(0, T.loc[o, "AARD"].max() * 1.6); a.set_title(t, loc="left")
    f.tight_layout(); save(f, "FigS2_model_comparison")


@fig
def FigS3():
    c = pd.read_csv(f"{R}/physical/representative_curves.csv"); cols = [C_TS, C_CR, "#e34948", "#008300", C_CAT]
    f, a = plt.subplots(figsize=(10, 7))
    for (mx, g), col in zip(c.groupby("mixture", sort=False), cols):
        a.plot(g.T_K, g.eta_final, color=col, lw=1.8)
        d = per[per.mixture == mx]; trn, tst = d[d.subset != "test"], d[d.subset == "test"]
        a.scatter(trn.T_K, trn.eta_exp, s=34, color=col, edgecolor="white", lw=0.8, zorder=3, label=mx.replace(" | x=", ", x_HBA = "))
        a.scatter(tst.T_K, tst.eta_exp, s=34, facecolor="white", edgecolor=col, lw=1.5, zorder=3); a.scatter(d.T_K, d.eta_GC, s=26, marker="x", color=col, lw=1, alpha=0.8, zorder=3)
    h, l = a.get_legend_handles_labels()
    h += [Line2D([], [], color=MUTED, lw=1.8), Line2D([], [], marker="o", ls="", mfc=MUTED, mec="white", ms=7), Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=7), Line2D([], [], marker="x", ls="", color=MUTED, ms=7)]
    l += ["CR-TS-MLP-B (continuous)", "Experimental, training partition", "Experimental, test partition", "GC model"]
    a.legend(h, l, fontsize=9.5, loc="upper right"); a.set_yscale("log"); a.set_xlabel("T / K"); a.set_ylabel("η / mPa·s"); a.set_title("Temperature dependence of representative DESs", loc="left")
    f.tight_layout(); save(f, "FigS3_temperature_trends")


@fig
def FigS4():
    te = per[per.subset == "test"]; vr = per[per.subset == "V_rec"]
    f, ax = plt.subplots(1, 3, figsize=(18, 5.2))
    for d, n, ls in [(vr, "V_rec", "-"), (te, "Test", "--")]:
        for col, lab, c in [("EDL_epistemic_var", "EDL epistemic", C_CR), ("final_pred_scale_ln", "CR-TS-MLP-B posterior", C_FIN), ("Hetero_sd_ln", "Heteroscedastic ens.", C_TS)]:
            o = np.argsort(d[col].values); A_ = ard(d, FINAL if col == "final_pred_scale_ln" else ("EDL" if col.startswith("EDL") else "Hetero-ensemble")).values[o]
            ax[0].plot(100 * np.arange(1, len(A_) + 1) / len(A_), np.cumsum(A_) / np.arange(1, len(A_) + 1), color=c, ls=ls, lw=1.5, label=f"{n}: {lab}")
    ax[0].set_xlabel("Samples retained (lowest predicted variance first) / %"); ax[0].set_ylabel("AARD of retained samples / %"); ax[0].legend(fontsize=9.5, ncol=1)
    ax[0].set_title("(a) Risk–coverage", loc="left")
    gc = pd.read_csv(f"{R}/grouped_cv/pred_pair_edl_pair.csv") if os.path.exists(f"{R}/grouped_cv/pred_pair_edl_pair.csv") else None
    groups = [("Test, seen\nmixture", te.EDL_epistemic_var[te.novelty == "seen_mixture"]), ("Test, unseen\nmixture", te.EDL_epistemic_var[te.novelty != "seen_mixture"])]
    if gc is not None: groups.append(("Pair held out\n(grouped CV)", gc.epistemic_var))
    ax[1].boxplot([g for _, g in groups], tick_labels=[f"{n}\n(N = {len(g)})" for n, g in groups], widths=0.5, medianprops=dict(color=INK), boxprops=dict(color=MUTED),
                  whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED), flierprops=dict(markeredgecolor=NEU, markersize=3))
    ax[1].set_yscale("log"); ax[1].set_ylabel("EDL epistemic component / [ln(η/mPa·s)]²"); ax[1].grid(axis="x", visible=False); ax[1].set_title("(b) Epistemic component by novelty", loc="left")
    q = pd.qcut(te.EDL_epistemic_var, 5, labels=False); a2 = ax[2]
    for col, lab, c, mdl in [("EDL_epistemic_var", "EDL epistemic", C_CR, "EDL"), ("final_pred_scale_ln", "CR-TS-MLP-B posterior", C_FIN, FINAL)]:
        q = pd.qcut(te[col].rank(method="first"), 5, labels=False); mm = [ard(te[q == k], mdl).mean() for k in range(5)]
        a2.plot(range(1, 6), mm, "o-", color=c, lw=1.5, label=lab)
    a2.set_xticks(range(1, 6), ["1\n(lowest)", "2", "3", "4", "5\n(highest)"]); a2.set_xlabel("Quintile of predicted variance (test)"); a2.set_ylabel("AARD / %"); a2.legend()
    a2.set_title("(c) Error vs predicted variance", loc="left")
    f.tight_layout(); save(f, "FigS4_uncertainty_usefulness")


@fig
def FigS5():
    pts = pd.read_csv(f"{R}/physical/heldout_pairs_points.csv"); cur = pd.read_csv(f"{R}/physical/heldout_pairs_curves.csv")
    pairs = list(dict.fromkeys(pts.pair)); f, ax = plt.subplots(2, 3, figsize=(18, 10.5)); ax = ax.ravel()
    for a, pr in zip(ax, pairs):
        P_ = pts[(pts.pair == pr) & (pts.model == TS)]; xs = sorted(P_.x_HBA.unique()); cm = plt.get_cmap("viridis", len(xs) + 1)
        for k, x in enumerate(xs):
            c = cm(k); d = P_[P_.x_HBA == x]; a.scatter(d.T_K, d.eta_exp, s=30, color=c, edgecolor="white", lw=0.6, zorder=3, label=f"x_HBA = {x:.3g}")
            for mdl, ls in ((TS, "-"), (CR, "--")):
                g = cur[(cur.pair == pr) & (cur.model == mdl) & np.isclose(cur.x_HBA, x)]; a.plot(g.T_K, g.eta_pred, color=c, ls=ls, lw=1.4)
        aa = {m: pts[(pts.pair == pr) & (pts.model == m)].ARD.mean() for m in (TS, CR)}; agc = (100 * (P_.eta_GC - P_.eta_exp).abs() / P_.eta_exp).mean()
        fm = lambda v: f"{v:.1f}%" if v < 1000 else f"{v:.1e}%"
        a.set_title(f"{pr}\nAARD: TS {fm(aa[TS])}, CR {fm(aa[CR])}, GC* {agc:.1f}%", loc="left", fontsize=11.5); a.set_yscale("log"); a.set_xlabel("T / K"); a.set_ylabel("η / mPa·s")
        lo, hi = P_.eta_exp.min() / 6, P_.eta_exp.max() * 6; a.set_ylim(lo, hi)
        if cur[(cur.pair == pr)].eta_pred.max() > hi: a.text(0.03, 0.97, "curves leave the plotted range", transform=a.transAxes, va="top", fontsize=10, color=MUTED)
        a.legend(fontsize=9, loc="upper right")
    f.legend([Line2D([], [], color=MUTED, lw=1.4), Line2D([], [], color=MUTED, lw=1.4, ls="--")], ["TS-MLP (pair held out)", "CR-TS-MLP (pair held out)"], loc="lower center", ncol=2, fontsize=11.5)
    f.tight_layout(rect=(0, 0.03, 1, 1)); save(f, "FigS5_heldout_pairs_temperature_curves")


@fig
def FigS6():
    names = [("EDL", "EDL (Student-t)", C_CR), ("Hetero-ensemble", "Heteroscedastic ensemble", C_TS), ("TS-MLP", "TS-MLP ensemble spread", NEU), ("CR-TS-MLP-B", "CR-TS-MLP-B posterior", C_FIN)]
    U = pd.read_csv(f"{R}/test/uncertainty_metrics.csv"); U = U[(U.set == "test_complete_743") & (U.stratum == "all")]
    f, ax = plt.subplots(1, 2, figsize=(15, 6))
    ax[0].plot([0, 1], [0, 1], color=INK, lw=0.9)
    for k, lab, c in names:
        p = f"{R}/test/calibration_curve_{k}.csv"
        if os.path.exists(p): cc = pd.read_csv(p); ax[0].plot(cc.nominal, cc.empirical, "o-", ms=3.5, color=c, lw=1.5, label=lab)
    ax[0].set_xlabel("Nominal central-interval probability"); ax[0].set_ylabel("Empirical coverage (test)"); ax[0].legend(); ax[0].set_title("(a) Calibration curves", loc="left"); ax[0].set_aspect("equal")
    lv = [50, 68, 80, 90, 95]; mm = {"EDL": "EDL", "Hetero-ensemble": "Hetero-ensemble", "TS-MLP": "TS-MLP deep ensemble (spread)", "CR-TS-MLP-B": FINAL}
    for k, lab, c in names:
        r = U[U.model == mm[k]]
        if len(r): ax[1].plot(lv, [100 * r[f"cov{l}"].iloc[0] for l in lv], "o-", color=c, lw=1.5, label=lab)
    ax[1].plot(lv, lv, color=INK, lw=0.9); ax[1].set_xlabel("Nominal level / %"); ax[1].set_ylabel("Empirical coverage / %"); ax[1].legend(); ax[1].set_title("(b) Coverage of central prediction intervals", loc="left")
    f.tight_layout(); save(f, "FigS6_calibration")


@fig
def FigS7():
    d = pd.read_csv(f"{R}/validation/dev_log.csv"); d = d[d.name.str.startswith("loss_")]
    order = ["loss_mse", "loss_mae", "loss_huber05", "loss_logcosh", "loss_mix30", "loss_mix50", "loss_mix70", "loss_mix90", "loss_tail10"]
    lab = {"loss_mse": "MSE", "loss_mae": "MAE", "loss_huber05": "Huber\n(δ=0.05)", "loss_logcosh": "log-cosh", "loss_mix30": "Mix\nα=0.3", "loss_mix50": "Mix\nα=0.5",
           "loss_mix70": "Mix\nα=0.7", "loss_mix90": "Mix\nα=0.9", "loss_tail10": "MSE +\nCVaR"}
    order = [o for o in order if o in set(d.name)]
    f, ax = plt.subplots(1, 3, figsize=(18, 5))
    for a, k, t in zip(ax, ["AARD", "CVaR1", "MaxARD"], ["(a) AARD", "(b) CVaR1% (mean ARD of worst 1%)", "(c) Maximum ARD"]):
        s = d[d.seed.astype(str) != "ens"]; e = d[d.seed.astype(str) == "ens"].set_index("name")
        mu = [s[s.name == o][k].mean() for o in order]; sd = [s[s.name == o][k].std() for o in order]; x = np.arange(len(order))
        for xi, o, m_, s_ in zip(x, order, mu, sd):
            a.errorbar(xi - 0.12, m_, yerr=s_, fmt="o", ms=7, color=C_FIN if o == "loss_mix70" else MUTED, capsize=3, lw=1.2, label="seed mean ± SD" if xi == 0 else None)
        a.scatter(x + 0.12, [e.loc[o, k] for o in order], color=INK, marker="D", s=30, zorder=3, label="3-seed ensemble")
        a.set_xticks(x, [lab[o] for o in order], fontsize=10); a.set_ylabel(f"{k} on V_rec / %"); a.set_title(t, loc="left"); a.grid(axis="x", visible=False)
    ax[0].legend(); f.tight_layout(); save(f, "FigS7_loss_study")


@fig
def FigS8():
    v = pd.read_csv(f"{R}/validation/dev_log.csv"); g = pd.read_csv(f"{R}/grouped_cv/gcv_log.csv"); g = g[(g.novelty.isna()) & (g.grouping == "pair")] if "novelty" in g else g
    ab = ["A1_T_x", "A2_T_x_MW_class", "A3_plus_GCcounts", "A4_plus_Mordred2D", "A5_full", "A6_full_minus_class", "A7_full_plus_3D"]
    lab = {"A1_T_x": "T, x", "A2_T_x_MW_class": "+ MW,\nclass", "A3_plus_GCcounts": "+ GC\ncounts", "A4_plus_Mordred2D": "+ Mordred\n2D", "A5_full": "Full\n(final)",
           "A6_full_minus_class": "Full −\nclass", "A7_full_plus_3D": "Full +\n3D"}
    ok = [a for a in ab if (v.name == f"abl_{a}").any()]; nm = lambda a: "ts_final" if a == "A5_full" else f"abl_{a}"
    gv = lambda a, k: float(g[g.name == nm(a)][k].iloc[-1]) if (g.name == nm(a)).any() else np.nan
    panels = [([float(v[v.name == f"abl_{a}"].AARD.iloc[-1]) for a in ok], "(a) V_rec: AARD", "AARD / %", True, C_TS),
              ([gv(a, "MedARD") for a in ok], "(b) Pair held out: median ARD", "Median ARD / %", False, C_CR),
              ([gv(a, "AARD") for a in ok], "(c) Pair held out: AARD (log scale)", "AARD / %", True, C_CR)]
    f, ax = plt.subplots(1, 3, figsize=(20, 5.4))
    for a, (vals, t, yl, lg, c) in zip(ax, panels):
        x = np.arange(len(ok)); b = a.bar(x, vals, 0.62, color=[C_FIN if o == "A5_full" else c for o in ok], edgecolor="white")
        for bb, val in zip(b, vals):
            if np.isfinite(val): a.text(bb.get_x() + bb.get_width() / 2, val * (1.08 if lg else 1.02), f"{val:.1f}", ha="center", va="bottom", fontsize=10, color=MUTED)
        if lg: a.set_yscale("log")
        a.set_xticks(x, [lab[o] for o in ok], fontsize=10.5); a.set_ylabel(yl); a.set_title(t, loc="left"); a.grid(axis="x", visible=False)
    f.tight_layout(); save(f, "FigS8_ablation")


@fig
def FigS9():
    v = pd.read_csv(f"{R}/validation/dev_log.csv"); g = pd.read_csv(f"{R}/grouped_cv/gcv_log.csv"); g = g[g.novelty.isna()] if "novelty" in g else g
    W = [64, 128, 256, 448]; nm = lambda w: f"cap_w{w}" if w != 448 else "ts_final"
    row = lambda d, n, k: float(d[d.name == n][k].iloc[-1])
    f, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].plot(W, [row(v, f"cap_w{w}", "AARD") for w in W], "o-", color=C_TS, lw=1.6, label="AARD"); ax[0].plot(W, [row(v, f"cap_w{w}", "MedARD") for w in W], "s--", color=C_TS, lw=1.2, label="median ARD")
    gp = g[g.grouping == "pair"]
    ax[1].plot(W, [row(gp, nm(w), "AARD") for w in W], "o-", color=C_CR, lw=1.6, label="AARD"); ax[1].plot(W, [row(gp, nm(w), "MedARD") for w in W], "s--", color=C_CR, lw=1.2, label="median ARD")
    for a, t in zip(ax, ["(a) Sample-level validation (V_rec)", "(b) Pair-held-out grouped CV"]):
        a.set_xscale("log", base=2); a.set_xticks(W, [str(w) for w in W]); a.set_xlabel("Hidden units per layer (two layers)"); a.set_ylabel("ARD on η / %"); a.legend(); a.set_title(t, loc="left"); a.set_ylim(0, None)
    f.tight_layout(); save(f, "FigS9_capacity")


@fig
def FigS10():
    d = pd.read_csv(f"{R}/edl/edl_decomposition_checks.csv"); rp = pd.read_csv(f"{R}/edl/edl_replicates.csv")
    f, ax = plt.subplots(1, 3, figsize=(18, 5.2))
    ref = d[d.experiment.isin(["reference", "initialisation"])]
    red = pd.concat([d[d.experiment == "reference"].assign(lbl="100%"), d[d.experiment == "reduced data"].assign(lbl=lambda z: z.level.str.extract(r"^(\d+%)")[0])])
    ax[0].bar(range(len(red)), red.median_epistemic_Vrec, 0.6, color=C_CR, edgecolor="white"); ax[0].set_xticks(range(len(red)), [f"{l} of fitting\nmixtures" for l in red.lbl])
    ax[0].axhspan(ref.median_epistemic_Vrec.min(), ref.median_epistemic_Vrec.max(), color=NEU, alpha=0.5, lw=0, zorder=0, label="range over 3 seeds (100%)")
    ax[0].set_ylabel("Median epistemic component on V_rec"); ax[0].legend(fontsize=10); ax[0].set_title("(a) Reduced training data", loc="left"); ax[0].grid(axis="x", visible=False)
    noi = pd.concat([d[d.experiment == "reference"].assign(s=0.0), d[d.experiment == "label noise"].assign(s=lambda z: z.level.str.extract(r"N\(0, ([0-9.]+)")[0].astype(float))])
    base = float(noi[noi.s == 0].median_aleatoric_fit.iloc[0])
    ax[1].plot(noi.s, noi.median_aleatoric_fit, "o-", color=C_CR, lw=1.6, label="EDL aleatoric (fitting samples)"); ss = np.linspace(0, noi.s.max(), 50); ax[1].plot(ss, base + ss ** 2, "--", color=MUTED, lw=1.2, label="reference + s² (ideal)")
    ax[1].set_xlabel("Std. of added label noise s (ln units)"); ax[1].set_ylabel("Median aleatoric component"); ax[1].legend(fontsize=10); ax[1].set_title("(b) Controlled label noise", loc="left")
    ax[2].scatter(rp.var_between, rp.aleatoric_mean, s=34, color=C_CR, edgecolor="white"); lim = [min(rp.var_between.min(), rp.aleatoric_mean.min()) * 0.5, max(rp.var_between.max(), rp.aleatoric_mean.max()) * 2]
    ax[2].plot(lim, lim, color=INK, lw=0.9); ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlim(lim); ax[2].set_ylim(lim)
    ax[2].set_xlabel("Inter-source variance of ln η (same mixture, same T)"); ax[2].set_ylabel("EDL aleatoric component"); ax[2].set_title(f"(c) Repeated measurements ({len(rp)} groups)", loc="left")
    f.tight_layout(); save(f, "FigS10_EDL_decomposition_checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", metavar="FIGURE",
                        help="Choose from " + ", ".join(FIGS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FIGURES,
                        help="Save the PNG and PDF files to this directory")
    args = parser.parse_args()
    names = args.figures or list(FIGS)
    unknown = [name for name in names if name not in FIGS]
    if unknown:
        parser.error("Unknown figure IDs: " + ", ".join(unknown))

    global FD
    FD = args.output_dir.resolve()
    FD.mkdir(parents=True, exist_ok=True)
    for name in names:
        style = SUPPLEMENT_STYLE if name.startswith("FigS") else paper.STYLE
        with plt.rc_context(style):
            FIGS[name]()

    ledger = (R if FD == DEFAULT_FIGURES else FD) / "figures_numbers.json"
    remembered = {}
    if args.figures and ledger.exists():
        remembered = {k: v for k, v in json.loads(ledger.read_text()).items()
                      if k.split(maxsplit=1)[0] not in names}
    remembered.update(NUM)
    ledger.write_text(json.dumps(remembered, indent=1) + "\n")


if __name__ == "__main__":
    main()
