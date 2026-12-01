"""Mixture-level Bayesian updating of the TS-MLP coefficients (empirical-Bayes / hierarchical step).

The TS-MLP gives, for every mixture m, prior coefficients theta0_m = (A, B, C) of
    ln eta(T) = A + B u + C u^2,   u = 1000/T - 1000/T_ref.
Training ("memory") records of the same mixture, {(u_i, y_i)}, update them by Bayesian linear
regression with prior N(theta0_m, diag(sA^2, sB^2, sC^2)) and noise N(0, se^2):
    theta_m = (Phi'Phi/se^2 + L)^-1 (Phi'y/se^2 + L theta0_m),   L = diag(1/sA^2, 1/sB^2, 1/sC^2)
    var[ln eta(u*)] = phi*' (Phi'Phi/se^2 + L)^-1 phi* + se^2      (posterior predictive)
A mixture with no memory records keeps theta0 (prior predictive variance phi*' S0 phi* + se^2).
Memory records are training-partition records only; no test labels are ever used."""
import numpy as np, torch


def ts_coefficients(models, X):
    """Mean (A, B, C) over ensemble members (quad head; ln units).  X: scaled inputs of those members.
    Works for TS-MLP and CR-TS-MLP members (both expose .theta)."""
    Xt = torch.tensor(X); out = []
    with torch.no_grad():
        for m in models: out.append(m.theta(Xt).numpy())
    return np.mean(out, 0)


def bayes_predict(theta0, u_eval, groups_eval, mem_u, mem_y, mem_groups, hp):
    """theta0: (n_eval, 3) prior coefficients; u_eval: (n_eval,); groups_eval: mixture keys;
    mem_*: memory records (u, ln eta, mixture key).  hp: se, sA, sB, sC.
    Returns predicted ln eta, predictive variance, number of memory records used."""
    se2 = hp["se"] ** 2; L = np.diag([1 / hp["sA"] ** 2, 1 / hp["sB"] ** 2, 1 / hp["sC"] ** 2])
    S0 = np.linalg.inv(L)
    idx = {}
    for j, g in enumerate(mem_groups): idx.setdefault(g, []).append(j)
    pred = np.empty(len(u_eval)); var = np.empty(len(u_eval)); nmem = np.zeros(len(u_eval), int)
    cache = {}
    for i, (u, g) in enumerate(zip(u_eval, groups_eval)):
        phi = np.array([1.0, u, u * u]); th0 = theta0[i]
        key = (g, tuple(np.round(th0, 10)))
        if key not in cache:
            js = idx.get(g, [])
            if js:
                Ph = np.stack([np.ones(len(js)), mem_u[js], mem_u[js] ** 2], 1); yy = mem_y[js]
                Sinv = Ph.T @ Ph / se2 + L; S = np.linalg.inv(Sinv)
                th = S @ (Ph.T @ yy / se2 + L @ th0)
            else:
                S, th = S0, th0
            cache[key] = (th, S, len(js))
        th, S, n = cache[key]
        pred[i] = phi @ th; var[i] = phi @ S @ phi + se2; nmem[i] = n
    return pred, var, nmem
