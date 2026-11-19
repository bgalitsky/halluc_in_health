"""Order effects for two dichotomous judgments (paper Section 9).

Quantum-like projective model (2-d real Hilbert space):
    state psi = (cos s, sin s); projector for "yes" on question Q at angle q.
    p_{A->B}(x, y) = || P_y^B P_x^A psi ||^2
Classical sequential model with anchoring (history-dependent transitions):
    p_{A->B}(x, y) = p_A^{first}(x) * p_B^{second}(y | x)  (separate parameters
    for each order), i.e. a first-order Markov chain over judgments.

Both are fitted by maximum likelihood on training episodes and compared by
held-out negative log-likelihood.  The QQ statistic is
    Delta_QQ = [p_AB(1,0)+p_AB(0,1)] - [p_BA(1,0)+p_BA(0,1)]
which the projective model constrains to 0.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

EPS = 1e-9


def _proj(theta):
    u = np.array([np.cos(theta), np.sin(theta)])
    P1 = np.outer(u, u)
    return {1: P1, 0: np.eye(2) - P1}


def quantum_probs(params):
    s, a, b = params
    psi = np.array([np.cos(s), np.sin(s)])
    PA, PB = _proj(a), _proj(b)
    out = {}
    for order, (P, Q) in {"AB": (PA, PB), "BA": (PB, PA)}.items():
        tab = np.zeros((2, 2))
        for x in (0, 1):
            for y in (0, 1):
                v = Q[y] @ P[x] @ psi
                tab[x, y] = v @ v
        out[order] = tab          # rows: first question's answer
    return out


def classical_probs(params):
    sig = 1 / (1 + np.exp(-np.clip(np.asarray(params), -30, 30)))
    out = {}
    for k, order in enumerate(("AB", "BA")):
        p1, q1, q0 = sig[3 * k: 3 * k + 3]
        tab = np.array([[(1 - p1) * (1 - q0), (1 - p1) * q0],
                        [p1 * (1 - q1), p1 * q1]])
        out[order] = tab
    return out


def nll(probs, counts):
    tot = 0.0
    n = 0
    for order in ("AB", "BA"):
        tot -= (counts[order] * np.log(probs[order] + EPS)).sum()
        n += counts[order].sum()
    return tot / max(n, 1)


def fit(model, counts, rng, restarts=20):
    f, k = (quantum_probs, 3) if model == "quantum" else (classical_probs, 6)
    best = None
    for _ in range(restarts):
        x0 = rng.uniform(0, np.pi, k) if model == "quantum" else rng.normal(0, 1, k)
        r = minimize(lambda p: nll(f(p), counts), x0, method="Nelder-Mead",
                     options=dict(maxiter=4000, xatol=1e-7, fatol=1e-9))
        if best is None or r.fun < best.fun:
            best = r
    return best.x, f


def qq_residual(tab):
    d_ab = tab["AB"][1, 0] + tab["AB"][0, 1]
    d_ba = tab["BA"][1, 0] + tab["BA"][0, 1]
    return d_ab - d_ba


def sample(probs, n_per_order, rng):
    counts = {}
    for order in ("AB", "BA"):
        p = probs[order].ravel()
        counts[order] = rng.multinomial(n_per_order, p / p.sum()).reshape(2, 2).astype(float)
    return counts


def empirical(counts):
    return {o: counts[o] / counts[o].sum() for o in counts}


def recovery_study(seed=0, n_train=600, n_test=600, reps=50):
    """Model-recovery check on synthetic data: does held-out NLL select the
    generating model, and is the QQ residual near 0 for projective data?"""
    rng = np.random.default_rng(seed)
    rows = []
    for gen in ("quantum", "classical"):
        for r in range(reps):
            if gen == "quantum":
                truth = quantum_probs(rng.uniform(0, np.pi, 3))
            else:
                # anchoring: first answer strongly pulls the second, asymmetric by order
                truth = classical_probs(rng.normal(0, 1.5, 6))
            tr = sample(truth, n_train, rng)
            te = sample(truth, n_test, rng)
            res = {}
            for m in ("quantum", "classical"):
                p, f = fit(m, tr, rng, restarts=8)
                res[m] = nll(f(p), te)
            rows.append(dict(generator=gen, rep=r,
                             nll_quantum=res["quantum"], nll_classical=res["classical"],
                             selected="quantum" if res["quantum"] < res["classical"] else "classical",
                             qq_true=qq_residual(truth), qq_emp=qq_residual(empirical(te))))
    return rows
