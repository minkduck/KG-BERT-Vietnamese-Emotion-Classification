"""Metrics (Section 6.4) and statistical tests."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def single_metrics(y, P):
    yhat = P.argmax(1)
    return {"macro_f1": 100 * f1_score(y, yhat, average="macro", zero_division=0),
            "accuracy": 100 * accuracy_score(y, yhat),
            "weighted_f1": 100 * f1_score(y, yhat, average="weighted", zero_division=0),
            "ece": 100 * ece(y, P)}


def multi_metrics(Y, P, thr=0.5):
    Yh = (P >= thr).astype(int)
    return {"macro_f1": 100 * f1_score(Y, Yh, average="macro", zero_division=0),
            "weighted_f1": 100 * f1_score(Y, Yh, average="weighted", zero_division=0),
            "micro_f1": 100 * f1_score(Y, Yh, average="micro", zero_division=0), "threshold": thr}


def best_threshold(Y, P):
    # low values included: with a frequency prior many labels never reach 0.10 (seen in smoke: OCAB on GoEmotions)
    grid = np.round(np.concatenate([np.arange(0.02, 0.10, 0.02), np.arange(0.10, 0.65, 0.05)]), 2)
    scores = [f1_score(Y, (P >= t).astype(int), average="macro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def ece(y, P, bins=15):
    conf, pred = P.max(1), P.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def concept_f1(C, G, M):
    out = {}
    for k in range(G.shape[1]):
        m = M[:, k] > 0
        if m.sum() < 5 or len(np.unique(G[m, k])) < 2:
            continue
        out[k] = 100 * f1_score(G[m, k], (C[m, k] > 0.5).astype(int), zero_division=0)
    return float(np.mean(list(out.values()))) if out else None, out


def fast_macro_f1(y, yhat, L):
    """Vectorised macro-F1 (%) for single-label predictions (used inside the bootstrap)."""
    tp = np.bincount(y[y == yhat], minlength=L).astype(float)
    pc = np.bincount(yhat, minlength=L).astype(float)
    tc = np.bincount(y, minlength=L).astype(float)
    denom = pc + tc
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return 100.0 * f1[tc + pc > 0].mean()


def fast_multi_macro_f1(Y, Yh):
    tp = (Y * Yh).sum(0); denom = Y.sum(0) + Yh.sum(0)
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return 100.0 * f1.mean()


# ----------------------------------------------------------------------------- statistics
def paired_bootstrap(y, PA_list, PB_list, metric, n=10000, seed=0, multi=False):
    """Mean-over-seeds metric difference A-B with paired bootstrap over test instances."""
    rnd = np.random.RandomState(seed)
    N = len(y)
    def score(Ps, idx):
        return np.mean([metric(y[idx], P[idx]) for P in Ps])
    base = score(PA_list, np.arange(N)) - score(PB_list, np.arange(N))
    diffs = np.empty(n)
    for i in range(n):
        idx = rnd.randint(0, N, N)
        diffs[i] = score(PA_list, idx) - score(PB_list, idx)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(base), (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))), float(min(1.0, p))


def wilcoxon_seeds(a, b):
    from scipy.stats import wilcoxon
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 2 or np.allclose(a, b):
        return float("nan")
    try:
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return float("nan")


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * p[ok][i])
        adj[i] = min(1.0, run)
    out[ok] = adj
    return out


def krippendorff_alpha_nominal(data):
    """data: (n_coders, n_items) with np.nan for missing. Nominal alpha."""
    data = np.asarray(data, dtype=float)
    vals = np.unique(data[~np.isnan(data)])
    if len(vals) < 2:
        return float("nan")
    o = np.zeros((len(vals), len(vals)))
    for j in range(data.shape[1]):
        col = data[:, j][~np.isnan(data[:, j])]
        mu = len(col)
        if mu < 2:
            continue
        for a in range(mu):
            for b in range(mu):
                if a != b:
                    o[np.searchsorted(vals, col[a]), np.searchsorted(vals, col[b])] += 1.0 / (mu - 1)
    n_c = o.sum(1)
    n = n_c.sum()
    Do = (o.sum() - np.trace(o)) / n
    De = (n * n - (n_c ** 2).sum()) / (n * (n - 1))
    return float(1 - Do / De) if De > 0 else float("nan")
