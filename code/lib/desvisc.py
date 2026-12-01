"""desvisc (revision 3): data, splits, models, losses, training and metrics.

Protocol
* Records: Dataset/records.csv (all 2,229 records of Yu et al. Table S1; no target-based exclusion).
* Partition: Yu et al. `Set` (1,486 training / 743 test).  Test records are used ONLY by
  code/evaluation/ scripts after every model is frozen.
* Inside the training partition:
    fit / V_rec : record-level validation drawn within mixtures (split_dev)
    grouped CV  : 5-fold CV holding out whole mixtures, pairs, HBAs, HBDs or literature sources
                  (group_folds); the feature preprocessor is refitted inside every fold.
* Target: ln(eta / mPa s).  AARD and maximum ARD on eta after exp() (Yu et al. Eq. 9).
"""
import os, math, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SPLIT_SEED, VAL_FRAC = 2026, 0.20
U_LO = None   # set per model from the temperature range


# ----------------------------------------------------------------------------- data and splits
def load_records():
    rec = pd.read_csv(f"{ROOT}/Dataset/records.csv")
    rec["ln_eta"] = np.log(rec.eta_exp.values)
    return rec


def split_dev(rec, val_frac=VAL_FRAC, seed=SPLIT_SEED):
    """fit / V_rec inside the training partition: within every mixture with >= 3 training records,
    ~val_frac of them go to V_rec and >= 2 stay in fit.  Returns (fit, val, test) row indices."""
    dev = np.where(rec.Set.values == "training")[0]; test = np.where(rec.Set.values == "test")[0]
    rng = np.random.default_rng(seed); keys = rec.mixture.values[dev]; val = []
    for k in np.unique(keys):
        members = dev[keys == k]
        if len(members) < 3: continue
        n_v = min(int(np.floor(val_frac * len(members) + rng.random())), len(members) - 2)
        if n_v > 0: val.extend(rng.choice(members, n_v, replace=False))
    val = np.sort(np.array(val)); return np.setdiff1d(dev, val), val, test


def group_folds(rec, by, k=5, seed=7):
    """k folds over the TRAINING partition holding out whole groups (by = mixture | pair | HBA | HBD | Ref).
    Greedy size balancing; every group is held out exactly once."""
    dev = np.where(rec.Set.values == "training")[0]; keys = rec[by].values[dev]
    uniq, counts = np.unique(keys, return_counts=True); rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq)); load = np.zeros(k); assign = {}
    for i in sorted(order, key=lambda i: -counts[i]):
        f = int(np.argmin(load + rng.random(k) * 1e-3)); assign[uniq[i]] = f; load[f] += counts[i]
    fo = np.array([assign[x] for x in keys])
    return [(dev[fo != f], dev[fo == f]) for f in range(k)]


NOVELTY = ["seen_mixture", "new_comp", "known_parts", "new_component"]


def novelty(rec, train_idx, eval_idx):
    """Novelty of evaluation records relative to training records (component identities only)."""
    sm, sp = set(rec.mixture.values[train_idx]), set(rec.pair.values[train_idx])
    sa, sd = set(rec.HBA.values[train_idx]), set(rec.HBD.values[train_idx]); out = []
    for i in eval_idx:
        m, p, a, d = rec.mixture.values[i], rec.pair.values[i], rec.HBA.values[i], rec.HBD.values[i]
        out.append("seen_mixture" if m in sm else "new_comp" if p in sp else "known_parts" if (a in sa and d in sd) else "new_component")
    return np.array(out)


class Scaler:
    def __init__(self, X, y):
        self.mx, self.sx = X.mean(0), X.std(0); self.sx[self.sx == 0] = 1.0
        self.my, self.sy = float(y.mean()), float(y.std())

    def x(self, X): return ((X - self.mx) / self.sx).astype(np.float32)
    def to_dict(self): return dict(mx=self.mx.tolist(), sx=self.sx.tolist(), my=self.my, sy=self.sy)

    @classmethod
    def from_dict(cls, d):
        s = cls.__new__(cls); s.mx, s.sx = np.array(d["mx"]), np.array(d["sx"]); s.my, s.sy = d["my"], d["sy"]; return s


# ----------------------------------------------------------------------------- models
ACTS = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}


def mlp(n_in, hidden, n_out, dropout, act="relu"):
    layers, d = [], n_in
    for h in hidden: layers += [nn.Linear(d, h), ACTS[act](), nn.Dropout(dropout)]; d = h
    layers += [nn.Linear(d, n_out)]; seq = nn.Sequential(*layers)
    for m in seq:
        if isinstance(m, nn.Linear): nn.init.xavier_uniform_(m.weight); nn.init.constant_(m.bias, 0.01)
    return seq


class Ctx:
    """Column bookkeeping shared by the structured models (built from the preprocessor's columns)."""
    def __init__(self, columns, scaler):
        c = list(columns); self.columns = c
        self.it, self.ix = c.index("T_K"), c.index("x_HBA")
        self.t_mu, self.t_sd = float(scaler.mx[self.it]), float(scaler.sx[self.it])
        self.x_mu, self.x_sd = float(scaler.mx[self.ix]), float(scaler.sx[self.ix])
        self.y_mu, self.y_sd = scaler.my, scaler.sy
        self.T_ref = self.t_mu
        self.ia = [i for i, n in enumerate(c) if n == "MW_HBA" or n.startswith("hba") or n.startswith("gcA")]
        self.id = [i for i, n in enumerate(c) if n == "MW_HBD" or n.startswith("hbd") or n.startswith("gcD")]
        self.itype = [i for i, n in enumerate(c) if n.startswith("type_")]
        self.nonT = [i for i in range(len(c)) if i != self.it]


class PlainMLP(nn.Module):
    def __init__(self, ctx, hp):
        super().__init__(); self.net = mlp(len(ctx.columns), hp["hidden"], 1, hp["dropout"], hp.get("act", "relu"))
    def forward(self, x): return self.net(x).squeeze(-1)


def temp_head(head, A, B, C, u, u_lo):
    if head == "phys":
        C = F.softplus(C); B = 2.0 * abs(u_lo) * C + F.softplus(B)
    return A + B * u + C * u * u


class TSMLP(nn.Module):
    """Temperature-structured MLP: network on all non-temperature inputs -> (A, B, C);
    ln eta = A + B u + C u^2, u = 1000/T - 1000/T_ref (T_ref = mean fitting temperature)."""
    def __init__(self, ctx, hp, n_extra=0):
        super().__init__(); self.ctx, self.head = ctx, hp.get("head", "quad")
        self.net = mlp(len(ctx.nonT), hp["hidden"], 3 + n_extra, hp["dropout"], hp.get("act", "relu"))
        nn.init.xavier_uniform_(self.net[-1].weight, gain=0.1)
        with torch.no_grad(): self.net[-1].bias[:3].copy_(torch.tensor([ctx.y_mu, 4.0, 0.0]))
        self.u_lo = 1000.0 / 400.0 - 1000.0 / ctx.T_ref

    def raw(self, x):
        c = self.ctx; T = x[:, c.it] * c.t_sd + c.t_mu; u = 1000.0 / T - 1000.0 / c.T_ref
        o = self.net(x[:, c.nonT]); ln = temp_head(self.head, o[:, 0], o[:, 1], o[:, 2], u, self.u_lo)
        return (ln - c.y_mu) / c.y_sd, o[:, 3:]

    def forward(self, x): return self.raw(x)[0]

    def theta(self, x):
        """Mixture-level coefficients (A, B, C) of ln eta = A + B u + C u^2 (ln units; quad head)."""
        return self.net(x[:, self.ctx.nonT])[:, :3]


class CRTSMLP(nn.Module):
    """Component-resolved TS-MLP: theta = x th_HBA + (1-x) th_HBD + x(1-x)[G0 + G1 (2x-1)], theta in {A,B,C}."""
    def __init__(self, ctx, hp):
        super().__init__(); self.ctx, self.head = ctx, hp.get("head", "quad"); dr, act = hp["dropout"], hp.get("act", "relu")
        self.netA = mlp(len(ctx.ia), hp["hidden_A"], 3, dr, act); self.netD = mlp(len(ctx.id), hp["hidden_D"], 3, dr, act)
        self.netI = mlp(len(ctx.ia) + len(ctx.id) + len(ctx.itype), hp["hidden_I"], 6, dr, act)
        for net in (self.netA, self.netD):
            nn.init.xavier_uniform_(net[-1].weight, gain=0.1)
            with torch.no_grad(): net[-1].bias.copy_(torch.tensor([ctx.y_mu, 3.5, 0.0]))
        nn.init.xavier_uniform_(self.netI[-1].weight, gain=0.1); nn.init.zeros_(self.netI[-1].bias)
        self.u_lo = 1000.0 / 400.0 - 1000.0 / ctx.T_ref

    def theta(self, x):
        """Mixture-level coefficients (A, B, C): x th_HBA + (1-x) th_HBD + Redlich-Kister excess term."""
        c = self.ctx; xf = (x[:, c.ix] * c.x_sd + c.x_mu).clamp(0, 1).unsqueeze(1)
        za, zd, zt = x[:, c.ia], x[:, c.id], x[:, c.itype]
        g = self.netI(torch.cat([za, zd, zt], 1))
        return xf * self.netA(za) + (1 - xf) * self.netD(zd) + xf * (1 - xf) * (g[:, :3] + g[:, 3:] * (2 * xf - 1))

    def forward(self, x):
        c = self.ctx; T = x[:, c.it] * c.t_sd + c.t_mu; u = 1000.0 / T - 1000.0 / c.T_ref
        th = self.theta(x)
        return (temp_head(self.head, th[:, 0], th[:, 1], th[:, 2], u, self.u_lo) - c.y_mu) / c.y_sd


class HeteroTSMLP(TSMLP):
    """TS-MLP with a heteroscedastic Gaussian variance output (deep-ensemble member)."""
    def __init__(self, ctx, hp): super().__init__(ctx, hp, n_extra=1)

    def forward(self, x): return self.raw(x)[0]

    def dist(self, x):
        m, e = self.raw(x); return m, F.softplus(e[:, 0]) + 1e-4     # mean and variance (standardised units)


class EDL(nn.Module):
    """Deep evidential regression (Amini et al. 2020).  gamma from the TS head; nu, alpha, beta
    from a second MLP on all inputs (softplus transforms; alpha = 1 + softplus)."""
    def __init__(self, ctx, hp):
        super().__init__(); self.ts = TSMLP(ctx, hp); self.unc = mlp(len(ctx.columns), hp["hidden_unc"], 3, hp["dropout"], hp.get("act", "relu"))

    def forward(self, x): return self.ts(x)

    def nig(self, x):
        g = self.ts(x); o = self.unc(x)
        return g, F.softplus(o[:, 0]) + 1e-6, F.softplus(o[:, 1]) + 1.0 + 1e-6, F.softplus(o[:, 2]) + 1e-6


def build(hp, ctx):
    kind = hp.get("model", "ts")
    return {"plain": PlainMLP, "ts": TSMLP, "cr": CRTSMLP, "hetero": HeteroTSMLP, "edl": EDL}[kind](ctx, hp)


# ----------------------------------------------------------------------------- losses (residual r in ln(eta) units)
def point_loss(hp, r):
    k = hp["loss"]; c = hp.get("c", 0.1)
    if k == "mse": return (r ** 2).mean()
    if k == "mae": return r.abs().mean()
    if k == "huber": return F.huber_loss(r, torch.zeros_like(r), delta=hp.get("delta", 0.05))
    if k == "mix":                                   # alpha * MSE/c^2 + (1 - alpha) * MAE/c
        a = hp.get("alpha", 0.5); return a * (r ** 2).mean() / c ** 2 + (1 - a) * r.abs().mean() / c
    if k == "logcosh": return (c ** 2) * torch.log(torch.cosh(r / c)).mean()
    if k == "tail":                                  # MSE + lambda * mean of the worst q fraction of r^2 (batch CVaR)
        s = r ** 2; kq = max(1, int(math.ceil(hp.get("q", 0.1) * len(s))))
        return s.mean() + hp.get("lam", 1.0) * torch.topk(s, kq).values.mean()
    raise ValueError(k)


def nig_nll(y, g, nu, a, b, lam):
    om = 2.0 * b * (1.0 + nu)
    nll = 0.5 * torch.log(math.pi / nu) - a * torch.log(om) + (a + 0.5) * torch.log(nu * (y - g) ** 2 + om) + torch.lgamma(a) - torch.lgamma(a + 0.5)
    return (nll + lam * torch.abs(y - g) * (2.0 * nu + a)).mean()


# ----------------------------------------------------------------------------- metrics
def ard(eta, pred): return 100 * np.abs(pred - eta) / eta
def aard(eta, pred): return float(ard(eta, pred).mean())


def cvar(a, q=0.01):
    a = np.sort(np.asarray(a))[::-1]; return float(a[:max(1, int(math.ceil(q * len(a))))].mean())


def criterion(eta, pred, w=0.1):
    """Pre-declared selection criterion: AARD + w * CVaR_1% (mean ARD of the worst 1% of records)."""
    a = ard(eta, pred); return float(a.mean() + w * cvar(a, 0.01))


def metrics(eta, pred):
    a = ard(eta, pred); lt, lp = np.log(eta), np.log(pred)
    return dict(N=len(eta), AARD=a.mean(), MedARD=np.median(a), P95ARD=np.percentile(a, 95), CVaR1=cvar(a), MaxARD=a.max(),
                R2_eta=1 - ((eta - pred) ** 2).sum() / ((eta - eta.mean()) ** 2).sum(), R2_ln=1 - ((lt - lp) ** 2).sum() / ((lt - lt.mean()) ** 2).sum(),
                RMSE_ln=np.sqrt(((lt - lp) ** 2).mean()), MAE_ln=np.abs(lt - lp).mean(), within5=(a <= 5).mean() * 100,
                within10=(a <= 10).mean() * 100, over20=(a > 20).mean() * 100, over30=(a > 30).mean() * 100)


# ----------------------------------------------------------------------------- training
def train_one(Xf, yf, scaler, ctx, hp, seed, Xv=None, yv_eta=None, log=None):
    """AdamW + one-cycle LR, fixed epoch budget.  With a validation set, the checkpoint with the lowest
    validation criterion (hp['ckpt'] = 'J' -> AARD + 0.1 CVaR1, 'aard' -> AARD) in the second half of
    training is kept; otherwise the final weights.  Supports point losses, 'nig' (EDL) and 'gauss' (hetero)."""
    torch.manual_seed(seed); np.random.seed(seed)
    m = build(hp, ctx); E, Bs = hp["epochs"], hp["batch"]
    opt = torch.optim.AdamW(m.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=E * int(np.ceil(len(Xf) / Bs)), pct_start=0.3)
    Xt = torch.tensor(Xf); yt = torch.tensor(((yf - scaler.my) / scaler.sy).astype(np.float32)); Xvt = torch.tensor(Xv) if Xv is not None else None
    g = torch.Generator().manual_seed(seed); best, state, best_ep = np.inf, None, E
    crit = (lambda e, p: criterion(e, p)) if hp.get("ckpt", "J") == "J" else aard
    for ep in range(E):
        m.train(); perm = torch.randperm(len(Xt), generator=g); tl = []
        for b in range(0, len(perm), Bs):
            ii = perm[b:b + Bs]; xb, yb = Xt[ii], yt[ii]; opt.zero_grad()
            if hp.get("model") == "edl":
                l = nig_nll(yb, *m.nig(xb), hp["lam"])
            elif hp.get("model") == "hetero":
                mu, var = m.dist(xb); l = (0.5 * torch.log(var) + 0.5 * (yb - mu) ** 2 / var).mean()
            else:
                l = point_loss(hp, (m(xb) - yb) * scaler.sy)
            l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step(); sched.step(); tl.append(l.item())
        if Xvt is not None and (ep >= E // 2 or log is not None):
            m.eval()
            with torch.no_grad(): pv = np.exp(m(Xvt).numpy() * scaler.sy + scaler.my)
            v = crit(yv_eta, pv)
            if log is not None:
                with torch.no_grad(): pf = np.exp(m(Xt).numpy() * scaler.sy + scaler.my)
                log.append(dict(epoch=ep + 1, lr=sched.get_last_lr()[0], train_loss=float(np.mean(tl)), fit_AARD=aard(np.exp(yf), pf), val_AARD=aard(yv_eta, pv), val_J=criterion(yv_eta, pv)))
            if ep >= E // 2 and v < best: best, best_ep, state = v, ep + 1, {k: t.clone() for k, t in m.state_dict().items()}
    if state is not None: m.load_state_dict(state)
    m.eval(); return m, best, best_ep


def predict_ln(models, X, scaler):
    Xt = torch.tensor(X)
    with torch.no_grad(): P = np.stack([m(Xt).numpy() * scaler.sy + scaler.my for m in models])
    return P.mean(0), P
