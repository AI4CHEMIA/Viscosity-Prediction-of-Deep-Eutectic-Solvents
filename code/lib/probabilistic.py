"""Probabilistic evaluation of predictive distributions for ln(eta) (all in ln units).

dist = ("normal", mu, sd)  or  ("t", mu, scale, df)   (arrays)
EDL predictive (Amini et al. 2020): Student-t with loc gamma, scale^2 = beta (1 + nu) / (nu alpha), df = 2 alpha.
Metrics: central-interval coverage at nominal levels, mean interval width (ln units and as a multiplicative
factor on eta), negative log-likelihood, CRPS (closed form for both families), calibration curve, and
risk-coverage of AARD when records are retained in order of increasing predicted variance."""
import numpy as np
from scipy import stats
from scipy.special import beta as Bfun

LEVELS = [0.5, 0.68, 0.8, 0.9, 0.95]


def _frozen(d):
    return stats.norm(d[1], d[2]) if d[0] == "normal" else stats.t(d[3], d[1], d[2])


def variance(d):
    if d[0] == "normal": return d[2] ** 2
    df = d[3]; return np.where(df > 2, d[2] ** 2 * df / np.maximum(df - 2, 1e-9), np.inf)


def nll(d, y): return float(-_frozen(d).logpdf(y).mean())


def crps(d, y):
    if d[0] == "normal":
        z = (y - d[1]) / d[2]
        return float((d[2] * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))).mean())
    nu, mu, s = d[3], d[1], d[2]; z = (y - mu) / s                     # Student-t closed form (Jordan et al. 2019)
    term = z * (2 * stats.t.cdf(z, nu) - 1) + 2 * stats.t.pdf(z, nu) * (nu + z ** 2) / (nu - 1) \
        - 2 * np.sqrt(nu) * Bfun(0.5, nu - 0.5) / ((nu - 1) * Bfun(0.5, 0.5 * nu) ** 2)
    return float((s * term).mean())


def coverage_table(d, y):
    f = _frozen(d); rows = []
    for lv in LEVELS:
        lo, hi = f.ppf(0.5 - lv / 2), f.ppf(0.5 + lv / 2)
        rows.append(dict(nominal=lv, empirical=float(((y >= lo) & (y <= hi)).mean()), mean_width_ln=float((hi - lo).mean()),
                         median_factor=float(np.median(np.exp((hi - lo) / 2)))))
    return rows


def calibration_curve(d, y, n=19):
    f = _frozen(d); lv = np.linspace(0.05, 0.95, n); emp = []
    for l in lv:
        lo, hi = f.ppf(0.5 - l / 2), f.ppf(0.5 + l / 2); emp.append(float(((y >= lo) & (y <= hi)).mean()))
    return lv, np.array(emp)


def miscalibration_area(d, y):
    lv, emp = calibration_curve(d, y); return float(np.mean(np.abs(emp - lv)))


def risk_coverage(var, ard, fractions=(0.5, 0.8, 0.9, 1.0)):
    o = np.argsort(var); a = np.asarray(ard)[o]; N = len(a)
    return {f"AARD_keep_{int(f * 100)}": float(a[:max(1, int(round(f * N)))].mean()) for f in fractions}


def summary(d, y, eta_pred=None, eta_true=None):
    out = dict(NLL=nll(d, y), CRPS=crps(d, y), miscal_area=miscalibration_area(d, y))
    for r in coverage_table(d, y):
        out[f"cov{int(r['nominal'] * 100)}"] = r["empirical"]; out[f"width{int(r['nominal'] * 100)}_ln"] = r["mean_width_ln"]
    if eta_pred is not None:
        a = 100 * np.abs(eta_pred - eta_true) / eta_true; v = variance(d)
        out.update(risk_coverage(v, a)); out["spearman_var_abs_err"] = float(stats.spearmanr(v, np.abs(np.log(eta_pred) - np.log(eta_true))).statistic)
    return out
