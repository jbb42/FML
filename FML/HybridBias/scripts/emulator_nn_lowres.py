#!/usr/bin/env python3
"""Neural-network emulator against N on the real low-resolution simulations, next to the Gaussian process
(emulator_lowres.py: same data, test set and error measure).

Network: inputs (Omega_cdm, w0, wa, n, mu0_equiv) scaled to [-1, 1]; a multilayer perceptron (SiLU) whose outputs are
the coefficients of the leading principal components of D for all 15 spectra together (k = 0.02-1 h/Mpc); trained with
Adam on the mean squared error of D itself; early stopping on 15% of the training cosmologies held out. Small
hyperparameter choice (width, weight decay) on that validation set; the final prediction is the mean of an ensemble
of ENSEMBLE networks with different initialisations and validation splits.

Training sets: N = 25 ... 300 (as for the GP) and ALL (every complete training cosmology pooled, ~675): how a network
scales beyond the production N.

    python3 scripts/emulator_nn_lowres.py   -> results/lowres_emu/nn_summary.txt, figures/emulator_nn_lowres.pdf
"""
import os
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import emulator_lowres as el  # noqa: E402

BASE = el.BASE
ENSEMBLE = 4
CONFIGS = [dict(width=64, depth=3, wd=0.0), dict(width=128, depth=3, wd=1e-6), dict(width=128, depth=4, wd=1e-5)]
N_PCA = 48
MAIN = [0, 5, 9, 12]


def train_one(X, Y, Xval, Yval, cfg, seed, epochs=8000):
    """One network: X [n, 5] in [-1, 1], Y [n, P] flattened D; returns a predict function and the validation MSE."""
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    mean = Y.mean(0)
    _, _, Vt = np.linalg.svd(Y - mean, full_matrices=False)
    V = torch.tensor(Vt[:N_PCA], dtype=torch.float64)  # orthonormal: MSE of coefficients = MSE of D
    scale = float(np.std((Y - mean) @ Vt[:N_PCA].T)) or 1.0
    layers, w_in = [], X.shape[1]
    for _ in range(cfg["depth"]):
        layers += [torch.nn.Linear(w_in, cfg["width"]), torch.nn.SiLU()]
        w_in = cfg["width"]
    net = torch.nn.Sequential(*layers, torch.nn.Linear(w_in, V.shape[0])).double()
    mean_t = torch.tensor(mean)
    tX, tY = torch.tensor(X), torch.tensor(Y)
    vX, vY = torch.tensor(Xval), torch.tensor(Yval)

    def forward(x):
        return mean_t + scale * net(x) @ V

    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=200, min_lr=1e-5)
    best, best_state, since = np.inf, None, 0
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.mean((forward(tX) - tY) ** 2)
        loss.backward()
        opt.step()
        with torch.no_grad():
            v = float(torch.mean((forward(vX) - vY) ** 2))
        sched.step(v)
        if v < best:
            best, best_state, since = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            since += 1
            if since > 800:
                break
    net.load_state_dict(best_state)

    def predict(x):
        with torch.no_grad():
            return forward(torch.tensor(x)).numpy()
    return predict, best


def fit(args):
    """Train on the cosmologies of one set; returns predictions for the test set [n_test, 15, nk]."""
    name, X, Y, Xte = args
    n_cos = len(X) // 3
    Xs, Xte_s = 2 * X - 1, 2 * Xte - 1
    Yf = Y.reshape(len(Y), -1)
    rng = np.random.default_rng(len(X))

    def split(seed):
        r = np.random.default_rng(seed)
        val_cos = r.choice(n_cos, max(2, int(0.15 * n_cos)), replace=False)
        val = np.isin(np.arange(len(X)) // 3, val_cos)
        return ~val, val

    # hyperparameters: the config with the lowest validation error on the first split
    tr, va = split(0)
    scores = [train_one(Xs[tr], Yf[tr], Xs[va], Yf[va], c, 0)[1] for c in CONFIGS]
    cfg = CONFIGS[int(np.argmin(scores))]
    preds = []
    for e in range(ENSEMBLE):
        tr, va = split(e + 1)
        predict, _ = train_one(Xs[tr], Yf[tr], Xs[va], Yf[va], cfg, int(rng.integers(1e9)))
        preds.append(predict(Xte_s))
    return name, np.mean(preds, 0).reshape((len(Xte),) + Y.shape[1:]), cfg


if __name__ == "__main__":
    Xte, Yte, K, ntest = el.dataset("test")
    sets = []
    for s in el.SETS:
        X, Y, _, n = el.dataset(s)
        if n >= 10:
            sets.append((s, n, X, Y))
    allX = np.concatenate([x for _, _, x, _ in sets])
    allY = np.concatenate([y for _, _, _, y in sets])
    sets.append(("ALL", len(allX) // 3, allX, allY))
    print("test cosmologies", ntest, "| training sets", [(s, n) for s, n, _, _ in sets], flush=True)
    with Pool(len(sets)) as pool:
        res = pool.map(fit, [(s, X, Y, Xte) for s, _, X, Y in sets])
    pred = {s: p for s, p, _ in res}
    cfgs = {s: c for s, _, c in res}

    gp_path = os.path.join(BASE, "emulator.npz")
    gp = np.load(gp_path) if os.path.exists(gp_path) else None

    def worst(p, specs, lo, hi):
        sel = (K > lo) & (K <= hi)
        return 100 * np.abs(p - Yte)[:, specs][:, :, sel].max(axis=(1, 2))

    lines = [f"NN vs GP, low-res simulations, {ntest} test cosmologies ({len(Yte)} mu models). Error = |D_emu - D_sim| "
             "in % of sqrt(P_ii P_jj), the largest over k in the range per test model; median (95th percentile)", ""]
    for label, specs in (("main four", MAIN), ("all 15", list(range(15)))):
        lines.append(label)
        lines.append("   N     " + "".join(f"k {lo:g}-{hi:g}: NN            GP              " for lo, hi in el.RANGES))
        for s, n, _, _ in sets:
            cells = []
            for lo, hi in el.RANGES:
                e = worst(pred[s], specs, lo, hi)
                g = ""
                if gp is not None and f"pred_{s}" in gp:
                    eg = worst(gp[f"pred_{s}"], specs, lo, hi)
                    g = f"{np.median(eg):.3f} ({np.percentile(eg, 95):.2f})"
                cells.append(f"{np.median(e):.3f} ({np.percentile(e, 95):.2f})   {g:16s}")
            lines.append(f"  {n:4d}   " + "  ".join(cells))
        lines.append("")
    lines.append("NN hyperparameters chosen: " + ", ".join(f"{s}: {c}" for s, c in cfgs.items()))
    open(os.path.join(BASE, "nn_summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # figure: median error against N, NN and GP, per k range
    INK, ORANGE, GRID = "#0b0b0b", "#eb6834", "#e6e5e0"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    Ns = [n for _, n, _, _ in sets]
    for ax, (lo, hi) in zip(axes, el.RANGES):
        nn = [np.median(worst(pred[s], MAIN, lo, hi)) for s, _, _, _ in sets]
        ax.plot(Ns, nn, "-o", color=ORANGE, lw=2, label="neural network")
        if gp is not None:
            gs = [(n, np.median(worst(gp[f"pred_{s}"], MAIN, lo, hi))) for s, n, _, _ in sets if f"pred_{s}" in gp]
            ax.plot([a for a, _ in gs], [b for _, b in gs], "-o", color=INK, lw=2, label="Gaussian process")
        ax.axvline(150, color="#52514e", lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(Ns)
        ax.set_xticklabels([str(n) for n in Ns])
        ax.set_xlabel("N cosmologies (3N μ models)")
        ax.set_title(f"k = {lo:g}-{hi:g} h/Mpc", loc="left", fontsize=11)
        ax.grid(True, color=GRID, lw=0.6)
    axes[0].set_ylabel(r"median largest error, main four  [% of $\sqrt{P_{ii}P_{jj}}$]")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Neural network against Gaussian process, real low-res simulations, z = 0 (dotted: production N = 150)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(el.ROOT, "figures", "emulator_nn_lowres.pdf"))
    print("Saved figures/emulator_nn_lowres.pdf")
