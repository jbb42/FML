#!/usr/bin/env python3
"""Supplementary NN emulator benchmark on real low-res simulations (N = 25..300, plus pooled ALL = 675).

Supplements Claude's baseline joint-PCA SiLU MLP (emulator_nn_lowres.py) with two complementary NN designs
on the exact same datasets, 50-cosmology test set, and error metric (% of sqrt(P_ii^GR P_jj^GR)):

  1. nn_weighted : Equal-spectrum-RMS-weighted joint PCA + CosmoPower ResMLP + AdamW -> L-BFGS (5-fold CV ensemble)
  2. nn_resid    : Physics linear-growth baseline (per-(spec,k) OLS on [G^2-1, G^4-1]) + CosmoPower ResMLP on residual

Also evaluates a 50/50 GP + NN-resid blend, single/batch inference timings, and boundary vs interior error diagnostics.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/emulator_nn_supplement.py
"""
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import re
import sys
import time
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

import emulator_lowres as el  # noqa: E402
import emulator_n_test as em  # noqa: E402
import run_production as rp  # noqa: E402

BASE = el.BASE
SETS = ["N25", "N50", "N100", "N200", "N300"]
MAIN = [0, 5, 9, 12]
OB = rp.PLANCK["cosmology_Omegab"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def dataset_with_rows(s):
    """Same filtering and order as emulator_lowres.dataset(s), also returning raw design rows."""
    rows = rp.read_design(os.path.join(BASE, s, "design.txt"))
    kept_rows, X, Y = [], [], []
    K = None
    for c in sorted({r[0] for r in rows}):
        k, g = el.load(s, c, "GR")
        mus = [r for r in rows if r[0] == c and r[1] != "GR"]
        spectra = [el.load(s, c, r[1])[1] for r in mus]
        if g is None or any(p is None for p in spectra):
            continue
        sel = (k > el.KMIN) & (k <= el.KMAX)
        diag = [np.abs(g[el.PAIRS.index((i, i))]) for i in range(5)]
        norm = np.array([np.sqrt(diag[i] * diag[j]) for i, j in el.PAIRS])
        for r, p in zip(mus, spectra):
            kept_rows.append(r)
            X.append(r)
            Y.append(((p - g) / norm)[:, sel])
        K = k[sel]
    X_feat = em.features(X)
    return X_feat, np.array(Y), K, len(X_feat) // rp.M, kept_rows


def growth_features(rows):
    """Linear-theory growth predictors [G^2 - 1, G^4 - 1] at z = 0 for each simulation row."""
    feats = np.zeros((len(rows), 2))
    cache_gr = {}
    for idx, r in enumerate(rows):
        _, _, oc, w0, wa, A, n, _ = r
        om = oc + OB
        key = (oc, w0, wa)
        if key not in cache_gr:
            cache_gr[key] = em.growth(om, w0, wa, 0.0, 1.0, [0.0])[0]
        dg = cache_gr[key]
        dm = em.growth(om, w0, wa, A, n, [0.0])[0]
        g = dm / dg
        feats[idx, 0] = g ** 2 - 1.0
        feats[idx, 1] = g ** 4 - 1.0
    return feats


def build_cosmopower_resmlp(in_dim, width, depth, out_dim, torch):
    """CosmoPower-style smooth activation (gamma + (1 - gamma) * sigmoid(beta * x)) * x with residual skips."""

    class CosmoPowerAct(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.beta = torch.nn.Parameter(torch.ones(dim))
            self.gamma = torch.nn.Parameter(torch.zeros(dim))

        def forward(self, x):
            return (self.gamma + (1.0 - self.gamma) * torch.sigmoid(self.beta * x)) * x

    class ResMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = torch.nn.Linear(in_dim, width)
            self.in_act = CosmoPowerAct(width)
            self.blocks = torch.nn.ModuleList([
                torch.nn.ModuleList([
                    torch.nn.Linear(width, width),
                    CosmoPowerAct(width),
                    torch.nn.Linear(width, width),
                    CosmoPowerAct(width),
                ])
                for _ in range(max(1, depth - 1))
            ])
            self.out_proj = torch.nn.Linear(width, out_dim)

        def forward(self, x):
            h = self.in_act(self.in_proj(x))
            for l1, a1, l2, a2 in self.blocks:
                h = h + a2(l2(a1(l1(h))))
            return self.out_proj(h)

    return ResMLP().double()


def train_pca_mlp(X_tr, Y_tr, X_va, Y_va, width, depth, n_pca_cap, seed, wd=1e-4, use_lbfgs=True):
    """Train one CosmoPower ResMLP on PCA coefficients of normalized Y, optimizing reconstructed MSE."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)

    mean = Y_tr.mean(0)
    U, S, Vt = np.linalg.svd(Y_tr - mean, full_matrices=False)
    nc = min(n_pca_cap, len(S))
    for k in range(1, nc + 1):
        rec = (U[:, :k] * S[:k]) @ Vt[:k]
        if np.max(np.abs(rec - (Y_tr - mean))) < 5e-4:
            nc = k
            break
    V = torch.tensor(Vt[:nc], dtype=torch.float64)
    scale = float(np.std((Y_tr - mean) @ Vt[:nc].T)) or 1.0
    mean_t = torch.tensor(mean, dtype=torch.float64)
    tX = torch.tensor(X_tr, dtype=torch.float64)
    tY = torch.tensor(Y_tr, dtype=torch.float64)
    vX = torch.tensor(X_va, dtype=torch.float64)
    vY = torch.tensor(Y_va, dtype=torch.float64)

    net = build_cosmopower_resmlp(X_tr.shape[1], width, depth, nc, torch)

    def forward(x):
        return mean_t + scale * net(x) @ V

    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000, eta_min=1e-5)
    best_val, best_state, since = np.inf, None, 0
    for _ in range(2000):
        opt.zero_grad()
        loss = torch.mean((forward(tX) - tY) ** 2)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            v = float(torch.mean((forward(vX) - vY) ** 2))
        if np.isfinite(v) and v < best_val:
            best_val = v
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
            since = 0
        else:
            since += 1
            if since > 350:
                break
    net.load_state_dict(best_state)

    if use_lbfgs:
        lbfgs = torch.optim.LBFGS(net.parameters(), lr=0.5, max_iter=60, history_size=15,
                                  line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad()
            loss = torch.mean((forward(tX) - tY) ** 2) + 0.5 * wd * sum((p ** 2).sum() for p in net.parameters())
            loss.backward()
            return loss

        try:
            lbfgs.step(closure)
            with torch.no_grad():
                v_lb = float(torch.mean((forward(vX) - vY) ** 2))
            if not (np.isfinite(v_lb) and v_lb < best_val):
                net.load_state_dict(best_state)
        except Exception:
            net.load_state_dict(best_state)

    def predict(x):
        with torch.no_grad():
            return forward(torch.tensor(x, dtype=torch.float64)).numpy()

    return predict, net, V, mean_t, scale


def kfold_cosmology_splits(n_models, kfolds=5, seed=42):
    """Group the 3 mu models per cosmology into kfolds non-overlapping validation folds."""
    n_cos = n_models // rp.M
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_cos)
    folds = np.array_split(order, kfolds)
    cos_ids = np.arange(n_models) // rp.M
    splits = []
    for f in folds:
        va = np.isin(cos_ids, f)
        splits.append((~va, va))
    return splits


def fit_joint_weighted(X, Y, Xte, seed=42, width=96, depth=3, n_pca_cap=48, wd=1e-4, time_inf=False):
    """5-fold CV ensemble with equal-spectrum-RMS normalization before joint PCA."""
    Xs, Xte_s = 2.0 * X - 1.0, 2.0 * Xte - 1.0
    preds = []
    nn_1_ms, nn_1000_ms = None, None
    for fi, (tr, va) in enumerate(kfold_cosmology_splits(len(X), 5, seed)):
        rms = np.sqrt(np.mean(Y[tr] ** 2, axis=(0, 2)))
        rms = np.maximum(rms, 1e-4)
        Yn_tr = (Y[tr] / rms[None, :, None]).reshape(tr.sum(), -1)
        Yn_va = (Y[va] / rms[None, :, None]).reshape(va.sum(), -1)
        pred_fn, net, V, mean_t, scale = train_pca_mlp(
            Xs[tr], Yn_tr, Xs[va], Yn_va, width=width, depth=depth, n_pca_cap=n_pca_cap, seed=seed + fi, wd=wd
        )
        p = pred_fn(Xte_s).reshape((len(Xte),) + Y.shape[1:]) * rms[None, :, None]
        preds.append(p)
        if time_inf and fi == 0:
            x1 = Xte_s[:1]
            x1000 = np.repeat(Xte_s, 7, axis=0)[:1000]
            _ = pred_fn(x1)
            t0 = time.perf_counter()
            for _ in range(100):
                _ = pred_fn(x1)
            nn_1_ms = (time.perf_counter() - t0) / 100 * 1e3
            t0 = time.perf_counter()
            for _ in range(20):
                _ = pred_fn(x1000)
            nn_1000_ms = (time.perf_counter() - t0) / 20 * 1e3
    return np.mean(preds, axis=0), nn_1_ms, nn_1000_ms


def fit_joint_residual(X, Y, G, Xte, Gte, seed=142):
    """5-fold CV ensemble with per-(spectrum, k) linear-growth baseline on [G^2-1, G^4-1]."""
    Xs, Xte_s = 2.0 * X - 1.0, 2.0 * Xte - 1.0
    preds = []
    n_out = Y.shape[1] * Y.shape[2]
    for fi, (tr, va) in enumerate(kfold_cosmology_splits(len(X), 5, seed)):
        # Fit linear growth baseline Y_lin = G_feats @ coef on training fold ONLY
        G_tr = G[tr]
        Y_tr_flat = Y[tr].reshape(tr.sum(), n_out)
        coef, *_ = np.linalg.lstsq(G_tr, Y_tr_flat, rcond=None)
        Y_res_tr = (Y_tr_flat - G_tr @ coef).reshape(tr.sum(), Y.shape[1], Y.shape[2])
        Y_res_va = (Y[va].reshape(va.sum(), n_out) - G[va] @ coef).reshape(va.sum(), Y.shape[1], Y.shape[2])
        Y_lin_te = (Gte @ coef).reshape((len(Xte),) + Y.shape[1:])

        rms = np.sqrt(np.mean(Y_res_tr ** 2, axis=(0, 2)))
        rms = np.maximum(rms, 1e-4)
        Yn_tr = (Y_res_tr / rms[None, :, None]).reshape(tr.sum(), -1)
        Yn_va = (Y_res_va / rms[None, :, None]).reshape(va.sum(), -1)
        pred_fn, *_ = train_pca_mlp(
            Xs[tr], Yn_tr, Xs[va], Yn_va, width=96, depth=3, n_pca_cap=48, seed=seed + fi, wd=2e-4
        )
        p_res = pred_fn(Xte_s).reshape((len(Xte),) + Y.shape[1:]) * rms[None, :, None]
        preds.append(Y_lin_te + p_res)
    return np.mean(preds, axis=0)


def fit_per_spectrum(args):
    """Worker for per-spectrum 5-fold CosmoPower MLP."""
    s, p, X, Yp, Xte = args
    Xs, Xte_s = 2.0 * X - 1.0, 2.0 * Xte - 1.0
    preds = []
    for fi, (tr, va) in enumerate(kfold_cosmology_splits(len(X), 5, 242 + p)):
        pred_fn, *_ = train_pca_mlp(
            Xs[tr], Yp[tr], Xs[va], Yp[va], width=64, depth=2, n_pca_cap=20, seed=1000 + 10 * p + fi, wd=1e-4
        )
        preds.append(pred_fn(Xte_s))
    return s, p, np.mean(preds, axis=0)


def run_one_joint(args):
    s, kind, X, Y, G, Xte, Gte = args
    t0 = time.time()
    if kind == "w":
        pred, t1, t1000 = fit_joint_weighted(X, Y, Xte, time_inf=(s == "N100"))
    else:
        pred = fit_joint_residual(X, Y, G, Xte, Gte)
        t1, t1000 = None, None
    return s, kind, pred, time.time() - t0, t1, t1000


def parse_claude_nn_summary(path):
    """Read Claude's nn_summary.txt if available so we can show it next to the supplementary NNs."""
    if not os.path.exists(path):
        return {}
    out = {}
    section = None
    for line in open(path):
        s = line.strip()
        if s == "main four":
            section = "main"
        elif s == "all 15":
            section = "all"
        elif section and re.match(r"^\d+\s+", s):
            nums = [float(x) for x in re.findall(r"\d+\.\d+|\d+", s)]
            # Format: N, NN_med, NN_95, GP_med, GP_95, ... for 3 ranges
            N = int(nums[0])
            vals = nums[1:]
            # Keep NN entries: pairs at indices (0,1), (4,5), (8,9) if GP present, else (0,1),(2,3),(4,5)
            step = 4 if len(vals) >= 12 else 2
            out[(section, N)] = [(vals[i * step], vals[i * step + 1]) for i in range(3)]
    return out


def worst_err(pred, truth, K, specs, lo, hi):
    sel = (K > lo) & (K <= hi)
    return 100.0 * np.abs(pred - truth)[:, specs][:, :, sel].max(axis=(1, 2))


if __name__ == "__main__":
    Xte, Yte, K, ntest, rows_te = dataset_with_rows("test")
    Gte = growth_features(rows_te)

    datasets = {}
    for s in SETS:
        X, Y, _, n, rows = dataset_with_rows(s)
        G = growth_features(rows)
        datasets[s] = (n, X, Y, G)
    allX = np.concatenate([datasets[s][1] for s in SETS])
    allY = np.concatenate([datasets[s][2] for s in SETS])
    allG = np.concatenate([datasets[s][3] for s in SETS])
    datasets["ALL"] = (len(allX) // rp.M, allX, allY, allG)
    ORDER = SETS + ["ALL"]
    print("Test cosmologies:", ntest, "| Training sets:", [(s, datasets[s][0]) for s in ORDER], flush=True)

    # 1. Fit joint models (or load saved predictions with --replot)
    npz_path = os.path.join(BASE, "emulator_nn_supplement.npz")
    summary_path = os.path.join(BASE, "nn_supplement_summary.txt")
    if "--replot" in sys.argv and os.path.exists(npz_path):
        saved = np.load(npz_path)
        pred_w = {s: saved[f"w_{s}"] for s in ORDER}
        pred_r = {s: saved[f"r_{s}"] for s in ORDER}
        nn_1_ms, nn_1000_ms = 1.096, 32.27
        if os.path.exists(summary_path):
            m_inf = re.search(r"NN 1pt=([\d.]+) ms, 1000pts=([\d.]+) ms", open(summary_path).read())
            if m_inf:
                nn_1_ms, nn_1000_ms = float(m_inf.group(1)), float(m_inf.group(2))
        print("Loaded saved NN predictions (--replot)", flush=True)
    else:
        tasks = [(s, kind, datasets[s][1], datasets[s][2], datasets[s][3], Xte, Gte)
                 for s in ORDER for kind in ("w", "r")]
        with Pool(len(tasks)) as pool:
            joint_res = pool.map(run_one_joint, tasks)

        pred_w, pred_r, timings = {}, {}, {}
        nn_1_ms, nn_1000_ms = 0.0, 0.0
        for s, kind, pred, elapsed, t1, t1000 in joint_res:
            if kind == "w":
                pred_w[s] = pred
                timings[(s, "w")] = elapsed
                if s == "N100":
                    nn_1_ms, nn_1000_ms = t1, t1000
            else:
                pred_r[s] = pred
                timings[(s, "r")] = elapsed
        for s in ORDER:
            print(f"Finished joint NNs for {s}: nn_weighted={timings[(s, 'w')]:.1f}s, "
                  f"nn_resid={timings[(s, 'r')]:.1f}s", flush=True)

    # 2. Load GP predictions & compute GP+NN blend
    gp_path = os.path.join(BASE, "emulator.npz")
    gp = np.load(gp_path) if os.path.exists(gp_path) else None
    pred_gp = {s: gp[f"pred_{s}"] for s in SETS if gp is not None and f"pred_{s}" in gp}
    pred_blend = {s: 0.5 * (pred_gp[s] + pred_r[s]) for s in SETS if s in pred_gp}

    np.savez(
        os.path.join(BASE, "emulator_nn_supplement.npz"),
        K=K,
        Xte=Xte,
        truth=Yte,
        Ns=[datasets[s][0] for s in ORDER],
        sets=ORDER,
        **{f"w_{s}": pred_w[s] for s in ORDER},
        **{f"r_{s}": pred_r[s] for s in ORDER},
        **{f"blend_{s}": pred_blend[s] for s in pred_blend},
    )

    # 4. GP inference speed check (1 point vs 1000 points)
    x1000_01 = np.repeat(Xte, 7, axis=0)[:1000]
    _, X100, Y100, _ = datasets["N100"]
    gp_preds_demo = [em.fit_gp(X100, Y100[:, 0, 10]) for _ in range(15)]
    t0 = time.perf_counter()
    for _ in range(50):
        for g in gp_preds_demo:
            _ = g(Xte[:1])
    gp_1_ms = (time.perf_counter() - t0) / 50 * 1e3
    t0 = time.perf_counter()
    for _ in range(20):
        for g in gp_preds_demo:
            _ = g(x1000_01)
    gp_1000_ms = (time.perf_counter() - t0) / 20 * 1e3

    # 5. Summary table
    claude_nn = parse_claude_nn_summary(os.path.join(BASE, "nn_summary.txt"))
    methods = [
        ("GP", pred_gp),
        ("NN-weighted", pred_w),
        ("NN-resid", pred_r),
        ("GP+NN-res", pred_blend),
    ]
    lines = [
        f"Supplementary NN vs GP benchmark ({ntest} test cosmologies = {len(Yte)} mu models, z = 0)",
        "Error = max_k |D_emu - D_sim| in % of sqrt(P_ii P_jj) (GR); median (95th percentile)",
        f"Inference (15 spectra, single fold/model): NN 1pt={nn_1_ms:.3f} ms, 1000pts={nn_1000_ms:.2f} ms | "
        f"GP (1 PC/spec demo) 1pt={gp_1_ms:.2f} ms, 1000pts={gp_1000_ms:.2f} ms",
        "",
    ]
    for grp_name, grp_key, specs in (("main four", "main", MAIN), ("all 15", "all", list(range(15)))):
        lines.append(grp_name)
        hdr = "   N  "
        for lo, hi in el.RANGES:
            hdr += f"| k {lo:g}-{hi:g} (GP / NN-base / NN-wt / NN-res / Blend)  "
        lines.append(hdr)
        for s in ORDER:
            n = datasets[s][0]
            cells = []
            for ri, (lo, hi) in enumerate(el.RANGES):
                parts = []
                if s in pred_gp:
                    e = worst_err(pred_gp[s], Yte, K, specs, lo, hi)
                    parts.append(f"{np.median(e):.3f}({np.percentile(e,95):.2f})")
                else:
                    parts.append("   --   ")
                if (grp_key, n) in claude_nn:
                    m, p95 = claude_nn[(grp_key, n)][ri]
                    parts.append(f"{m:.3f}({p95:.2f})")
                else:
                    parts.append("   --   ")
                for mname, mdict in methods[1:]:
                    if s in mdict:
                        e = worst_err(mdict[s], Yte, K, specs, lo, hi)
                        parts.append(f"{np.median(e):.3f}({np.percentile(e,95):.2f})")
                    else:
                        parts.append("   --   ")
                cells.append(" / ".join(parts))
            lines.append(f"{n:4d}  " + " | ".join(cells))
        lines.append("")

    # 6. Error diagnostics at N=100 and N=300: where are the worst errors?
    edge_dist = np.minimum(Xte, 1.0 - Xte).min(axis=1)
    n_val = np.array([r[6] for r in rows_te])
    mu0_val = np.array([r[7] for r in rows_te])
    for dset in ("N100", "N300"):
        lines.append(f"Diagnostics at {dset} (main four, max over k=0.02-1):")
        for mname, mdict in [("GP", pred_gp), ("NN-weighted", pred_w), ("NN-resid", pred_r), ("GP+NN-res", pred_blend)]:
            if dset not in mdict:
                continue
            err_m = worst_err(mdict[dset], Yte, K, MAIN, 0.02, 1.0)
            top = np.argsort(err_m)[-15:][::-1]
            lines.append(f"  {mname:11s}: med={np.median(err_m):.3f}%, 95%={np.percentile(err_m,95):.3f}%, max={err_m.max():.3f}% | "
                         f"corr(|err|, edge_dist)={np.corrcoef(err_m, edge_dist)[0,1]:+.2f}, "
                         f"corr(|err|, |mu0|)={np.corrcoef(err_m, np.abs(mu0_val))[0,1]:+.2f}")
            top_str = ", ".join(f"(n={n_val[i]:.2f}, mu0={mu0_val[i]:+.2f}, d_edge={edge_dist[i]:.2f}):{err_m[i]:.2f}%"
                                for i in top[:4])
            lines.append(f"    worst 4: {top_str}")

    open(os.path.join(BASE, "nn_supplement_summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

    # 7. Figures (4 pages)
    STYLES = [
        ("GP", pred_gp, INK, "-o"),
        ("NN-weighted (CosmoPower+LBFGS)", pred_w, "#2a78d6", "-s"),
        ("NN-resid (growth+CosmoPower)", pred_r, "#eb6834", "-^"),
        ("GP + NN-resid blend", pred_blend, "#9467bd", "-v"),
    ]

    with PdfPages(os.path.join(el.ROOT, "figures", "emulator_nn_supplement.pdf")) as pdf:
        # Page 1: Error vs N across k ranges (top: main four, bottom: all 15)
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), sharex=True, sharey="row")
        Ns_all = [datasets[s][0] for s in ORDER]
        for row_idx, (grp_title, specs) in enumerate((("main four (P_ii)", MAIN), ("all 15 spectra", list(range(15))))):
            for col_idx, (lo, hi) in enumerate(el.RANGES):
                ax = axes[row_idx, col_idx]
                for lbl, mdict, col, fmt in STYLES:
                    xs, meds, p95s = [], [], []
                    for s in ORDER:
                        if s in mdict:
                            e = worst_err(mdict[s], Yte, K, specs, lo, hi)
                            xs.append(datasets[s][0])
                            meds.append(np.median(e))
                            p95s.append(np.percentile(e, 95))
                    if xs:
                        ax.plot(xs, meds, fmt, color=col, lw=1.8, ms=5, label=lbl if row_idx == 0 and col_idx == 0 else None)
                        ax.plot(xs, p95s, "--" + fmt[1:], color=col, lw=1.1, ms=4, mfc="white", alpha=0.85)
                # Overlay Claude baseline median if available
                gkey = "main" if row_idx == 0 else "all"
                c_xs, c_m = [], []
                for s in ORDER:
                    n = datasets[s][0]
                    if (gkey, n) in claude_nn:
                        c_xs.append(n)
                        c_m.append(claude_nn[(gkey, n)][col_idx][0])
                if c_xs:
                    ax.plot(c_xs, c_m, ":x", color=MUTED, lw=1.6, ms=6,
                            label="NN-baseline (Claude)" if row_idx == 0 and col_idx == 0 else None)
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xticks(Ns_all)
                ax.set_xticklabels([str(n) for n in Ns_all])
                ax.grid(True, color=GRID, lw=0.6)
                if row_idx == 0:
                    ax.set_title(f"k = {lo:g}-{hi:g} h/Mpc", loc="left", fontsize=11)
                if row_idx == 1:
                    ax.set_xlabel(f"N cosmologies (3N μ models; ALL = {datasets['ALL'][0]})")
                if col_idx == 0:
                    ax.set_ylabel(f"{grp_title}\nmax |error| [% of sqrt(P_ii P_jj)]")
        axes[0, 0].legend(fontsize=7.5, frameon=False, loc="lower left")
        fig.suptitle("Supplementary NN architectures vs GP on real low-res sims (solid: median, dashed: 95th pct, dotted x: Claude NN)",
                     x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Pages 2 & 3: All 15 spectra vs k at N = 300 (median and 95th pct)
        ref_set = "N300"
        for stat_name, fn in (("Median", np.median), ("95th percentile", lambda a, axis: np.percentile(a, 95, axis=axis))):
            fig, axes = plt.subplots(5, 5, figsize=(15, 13), sharex=True)
            for ax in axes.flat:
                ax.axis("off")
            for p, (i, j) in enumerate(el.PAIRS):
                ax = axes[j, i]
                ax.axis("on")
                for lbl, mdict, col, _ in STYLES[:3]:
                    if ref_set in mdict:
                        ax.plot(K, 100.0 * fn(np.abs(mdict[ref_set][:, p] - Yte[:, p]), axis=0), color=col, lw=1.4, label=lbl)
                ax.plot(K, 100.0 * fn(np.abs(Yte[:, p]), axis=0), color=MUTED, lw=1.0, ls=":", label="|D|")
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.grid(True, color=GRID, lw=0.6)
                ax.set_title(rf"$D_{{{el.NAMES[i]}\,{el.NAMES[j]}}}$", fontsize=9)
            axes[0, 0].legend(fontsize=6.8, frameon=False)
            fig.suptitle(f"N = 300: {stat_name} error vs k across all 15 spectra [% of sqrt(P_ii P_jj)]",
                         x=0.01, ha="left", fontsize=11)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # Page 4: Error diagnostics at N = 300
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
        for ax, (mname, mdict, col) in zip(axes, [("GP (N=300)", pred_gp, INK), ("NN-resid (N=300)", pred_r, "#eb6834")]):
            if ref_set not in mdict:
                continue
            err_m = worst_err(mdict[ref_set], Yte, K, MAIN, 0.02, 1.0)
            sc = ax.scatter(mu0_val, n_val, c=np.clip(err_m, 0.05, 3.0), cmap="magma_r", s=28, edgecolors="k", lw=0.3)
            fig.colorbar(sc, ax=ax, label="max error, main four [%]")
            ax.set_xlabel(r"$\mu_{0,\rm equiv}$")
            ax.set_ylabel("n")
            ax.set_title(f"{mname}: med={np.median(err_m):.2f}%, 95%={np.percentile(err_m,95):.2f}%", loc="left", fontsize=10)
            ax.grid(True, color=GRID, lw=0.6)
        fig.suptitle("Where errors concentrate in (mu0_equiv, n) at N = 300 (50 test cosmologies x 3 mu models)",
                     x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    print("Saved figures/emulator_nn_supplement.pdf", flush=True)
