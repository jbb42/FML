"""Emulators of D_ij = (P_mu - P_GR) / sqrt(P_ii^GR P_jj^GR), the change of the 15 spectra by mu, and their errors.

    X, Y, G, K = dataset(folder, z, nmax)      a design set (design.py) as inputs (unit-cube coordinates), targets D
                                               [n, 15, nk] (with the control variate, k = 0.02-1 h/Mpc) and the linear
                                               growth features [G^2 - 1, G^4 - 1], G = D_mu / D_GR at z
    gp_spectra({key: (X, Y, Xte)})             a Gaussian-process emulator per spectrum: PCA of D(k), one GP per component
    nn_ensemble(X, Y, Xte, G, Gte)             a neural network on all 15 spectra at once (PCA + a CosmoPower-style
                                               residual MLP, 5-fold ensemble), with G: the "physics-inspired" version that
                                               first fits D linearly in the growth features (by Antigravity, 2026-11-20)
    cells(pred, truth, K)                      the error: per test point the largest |D_emu - D| in % of sqrt(P_ii P_jj)
                                               over the main four spectra in each k range of RANGES, median / 95%
"""
import os
from multiprocessing import Pool

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

import design

PAIRS = [(i, j) for i in range(5) for j in range(i, 5)]  # The 15 spectra, as in spectra.py
MAIN = [PAIRS.index((i, i)) for i in range(4)]  # The main four: 11, dd, d2d2, s2s2
KMIN, KMAX = 0.02, 1.0
RANGES = [(0.02, 0.3), (0.3, 0.6), (0.6, 1.0)]


# ---------------------------------------------------------------------------------------------- data
def load(folder, z=0.0):
    """k and the 15 spectra with the control variate [15, nk] of a run, or (None, None) if not finished."""
    f = os.path.join(folder, f"snapshot_TestSim_z{z:.3f}", f"hybridbias_cv_z{z:.3f}.txt")
    if not os.path.exists(f):
        return None, None
    d = np.loadtxt(f)
    return d[:, 0], d[:, 2:17].T


def change(P_gr, P_mu):
    """D = (P_mu - P_GR) / sqrt(P_ii^GR P_jj^GR) for the 15 spectra [15, nk]."""
    diag = [np.abs(P_gr[PAIRS.index((i, i))]) for i in range(5)]
    return (P_mu - P_gr) / np.array([np.sqrt(diag[i] * diag[j]) for i, j in PAIRS])


def growth_features(p, z):
    """[G^2 - 1, G^4 - 1], G = D_mu / D_GR at z, for the design parameters p (the linear part of D)."""
    om = p["Omega_cdm"] + p["Omega_b"]
    G = design.growth([z], p["A"], p["n"], om, p["w0"], p["wa"])[0][0] / design.growth([z], 0.0, 1.0, om, p["w0"], p["wa"])[0][0]
    return [G ** 2 - 1, G ** 4 - 1]


def dataset(folder, z=0.0, nmax=None):
    """The first nmax cosmologies of a design set with GR and mu0 finished at z: unit-cube inputs X [n, dim], D
    [n, 15, nk] at KMIN < k <= KMAX, growth features G [n, 2], k, and the number of cosmologies asked for."""
    rows = design.read_design(folder)
    cosmologies = sorted({r[0] for r in rows})[:nmax]
    X, Y, G, K = [], [], [], None
    for c in cosmologies:
        (k, P_gr), (_, P_mu) = (load(os.path.join(folder, f"c{c:03d}", m), z) for m in ("GR", "mu0"))
        if P_gr is not None and P_mu is not None:
            p, u = next((p, u) for cc, m, p, u in rows if cc == c and m == "mu0")
            sel = (k > KMIN) & (k <= KMAX)
            X.append(u)
            Y.append(change(P_gr, P_mu)[:, sel])
            G.append(growth_features(p, z))
            K = k[sel]
    return np.array(X), np.array(Y), np.array(G), K, len(cosmologies)


# ---------------------------------------------------------------------------------------------- Gaussian processes
def kernel(X1, X2, ell):
    d = (X1[:, None, :] - X2[None, :, :]) / ell
    return np.exp(-0.5 * np.sum(d ** 2, -1))


def fit_gp(X, y):
    """Squared-exponential GP (one length per input) with zero mean on standardised y, its lengths and noise fitted by
    maximum likelihood (two starts); returns a predictor."""
    ys = y.std() or 1.0
    t = y / ys

    def nll(p):
        ell, noise = np.exp(p[:-1]), np.exp(p[-1])
        try:
            c = cho_factor(kernel(X, X, ell) + (noise + 1e-10) * np.eye(len(X)), lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        return 0.5 * t @ cho_solve(c, t) + np.sum(np.log(np.diag(c[0])))

    bounds = [(np.log(0.03), np.log(30))] * X.shape[1] + [(np.log(1e-10), np.log(1e-1))]
    best = min((minimize(nll, np.r_[np.full(X.shape[1], np.log(start)), np.log(1e-6)], method="L-BFGS-B",
                         bounds=bounds) for start in (0.5, 1.5)), key=lambda r: r.fun)
    ell, noise = np.exp(best.x[:-1]), np.exp(best.x[-1])
    alpha = cho_solve(cho_factor(kernel(X, X, ell) + (noise + 1e-10) * np.eye(len(X)), lower=True), t)
    return lambda Xs: ys * kernel(Xs, X, ell) @ alpha


def emulate(Xtr, Ytr, Xte, tol=1e-5):
    """PCA (components until the reconstruction error of the training set is < tol everywhere) + one GP each.
    Returns the prediction at Xte and the number of components."""
    mean = Ytr.mean(0)
    U, S, Vt = np.linalg.svd(Ytr - mean, full_matrices=False)
    for nc in range(1, len(S) + 1):
        if np.max(np.abs((U[:, :nc] * S[:nc]) @ Vt[:nc] - (Ytr - mean))) < tol:
            break
    coeff = U[:, :nc] * S[:nc]
    return mean + np.column_stack([fit_gp(Xtr, coeff[:, i])(Xte) for i in range(nc)]) @ Vt[:nc], nc


def _gp_job(args):
    key, p, X, y, Xte = args
    return key, p, emulate(X, y, Xte, tol=2e-4)[0]


def gp_spectra(sets, processes=40):
    """{key: (X, Y [n, 15, nk], Xte)} -> {key: prediction [ntest, 15, nk]}: per spectrum PCA + GPs, all in parallel."""
    jobs = [(key, p, X, Y[:, p], Xte) for key, (X, Y, Xte) in sets.items() for p in range(Y.shape[1])]
    out = {key: np.zeros((len(Xte), *Y.shape[1:])) for key, (X, Y, Xte) in sets.items()}
    with Pool(min(processes, len(jobs))) as pool:
        for key, p, pred in pool.imap_unordered(_gp_job, jobs):
            out[key][:, p] = pred
    return out


# ---------------------------------------------------------------------------------------------- neural network
def train_pca_mlp(X, Y, Xval, Yval, width, depth, n_pca, seed, wd):
    """One CosmoPower-style residual MLP (activation (gamma + (1 - gamma) sigmoid(beta x)) x, as Spurio Mancini et al.
    2022) whose outputs are the coefficients of the leading principal components of Y (until the training set is
    reproduced to 5e-4, at most n_pca), trained on the mean squared error of Y itself: AdamW with cosine decay, early
    stopping on the validation set, then a few L-BFGS steps if they lower the validation error. Returns a predictor."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    f64 = lambda a: torch.tensor(a, dtype=torch.float64)

    class Act(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.beta, self.gamma = torch.nn.Parameter(torch.ones(dim)), torch.nn.Parameter(torch.zeros(dim))

        def forward(self, x):
            return (self.gamma + (1.0 - self.gamma) * torch.sigmoid(self.beta * x)) * x

    class ResMLP(torch.nn.Module):
        def __init__(self, n_in, n_out):
            super().__init__()
            self.inp = torch.nn.Sequential(torch.nn.Linear(n_in, width), Act(width))
            self.blocks = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(width, width), Act(width),
                                                                   torch.nn.Linear(width, width), Act(width))
                                               for _ in range(max(1, depth - 1))])
            self.out = torch.nn.Linear(width, n_out)

        def forward(self, x):
            h = self.inp(x)
            for block in self.blocks:
                h = h + block(h)
            return self.out(h)

    mean = Y.mean(0)
    U, S, Vt = np.linalg.svd(Y - mean, full_matrices=False)
    nc = min(n_pca, len(S))
    for k in range(1, nc + 1):
        if np.max(np.abs((U[:, :k] * S[:k]) @ Vt[:k] - (Y - mean))) < 5e-4:
            nc = k
            break
    V, mean_t = f64(Vt[:nc]), f64(mean)
    scale = float(np.std((Y - mean) @ Vt[:nc].T)) or 1.0
    tX, tY, vX, vY = f64(X), f64(Y), f64(Xval), f64(Yval)
    net = ResMLP(X.shape[1], nc).double()
    forward = lambda x: mean_t + scale * net(x) @ V
    val_loss = lambda: float(torch.mean((forward(vX) - vY) ** 2))

    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000, eta_min=1e-5)
    best, best_state, since = np.inf, None, 0
    for _ in range(2000):
        opt.zero_grad()
        torch.mean((forward(tX) - tY) ** 2).backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            v = val_loss()
        if np.isfinite(v) and v < best:
            best, best_state, since = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        elif (since := since + 1) > 350:
            break
    net.load_state_dict(best_state)

    lbfgs = torch.optim.LBFGS(net.parameters(), lr=0.5, max_iter=60, history_size=15, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        loss = torch.mean((forward(tX) - tY) ** 2) + 0.5 * wd * sum((p ** 2).sum() for p in net.parameters())
        loss.backward()
        return loss

    try:
        lbfgs.step(closure)
        with torch.no_grad():
            if not (np.isfinite(val_loss()) and val_loss() < best):
                net.load_state_dict(best_state)
    except Exception:
        net.load_state_dict(best_state)

    def predict(x):
        with torch.no_grad():
            return forward(f64(x)).numpy()
    return predict


def nn_ensemble(X, Y, Xte, G=None, Gte=None, seed=142, width=96, depth=3, n_pca=48, wd=2e-4, folds=5, M=1):
    """The mean prediction [ntest, 15, nk] of `folds` networks, each trained with one fold of the cosmologies held out
    for early stopping (M mu models per cosmology stay together), on all 15 spectra at once, each divided by its rms
    so they count alike. With growth features G (and Gte), each network first fits Y at every (spectrum, k) by least
    squares in G on its training fold and learns only the rest. Inputs: unit-cube coordinates."""
    Xs, Xte_s = 2.0 * X - 1.0, 2.0 * Xte - 1.0
    cosmology = np.arange(len(X)) // M
    preds = []
    for i, held_out in enumerate(np.array_split(np.random.default_rng(seed).permutation(len(X) // M), folds)):
        va = np.isin(cosmology, held_out)
        flat = Y.reshape(len(Y), -1)
        coef = np.linalg.lstsq(G[~va], flat[~va], rcond=None)[0] if G is not None else np.zeros((1, flat.shape[1]))
        rest = (flat - (G @ coef if G is not None else 0)).reshape(Y.shape)
        rms = np.maximum(np.sqrt(np.mean(rest[~va] ** 2, axis=(0, 2))), 1e-4)[None, :, None]
        norm = (rest / rms).reshape(len(Y), -1)
        predict = train_pca_mlp(Xs[~va], norm[~va], Xs[va], norm[va], width, depth, n_pca, seed + i, wd)
        base = (Gte @ coef).reshape(len(Xte), *Y.shape[1:]) if G is not None else 0
        preds.append(base + predict(Xte_s).reshape(len(Xte), *Y.shape[1:]) * rms)
    return np.mean(preds, axis=0)


# ---------------------------------------------------------------------------------------------- errors
def worst(pred, truth, K, lo, hi, spectra=MAIN):
    """Per test point the largest |pred - truth| in % (of sqrt(P_ii P_jj)) over these spectra and lo < k <= hi."""
    return 100 * np.abs(pred - truth)[:, spectra][:, :, (K > lo) & (K <= hi)].max(axis=(1, 2))


def cells(pred, truth, K, spectra=MAIN, fmt="{:6.3f} / {:6.3f}", sep="     "):
    """"median / 95%" of worst() in each k range of RANGES, as one line of text."""
    return sep.join(fmt.format(np.median(e), np.percentile(e, 95))
                    for e in (worst(pred, truth, K, lo, hi, spectra) for lo, hi in RANGES))


HEADER = "  ".join(f"k {lo:g}-{hi:g}: med / 95%" for lo, hi in RANGES)
