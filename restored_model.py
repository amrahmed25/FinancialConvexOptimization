"""
FILE 5/6 - restored_model.py
============================
Task 5: "Restore convexity" (simplify the model / use a convex approximation).

Two ways are implemented:

1. 'approximation' (default) - Sequential convex approximation.
   ||w||^2 >= c  is replaced by its tangent (affine) lower bound at the current point w_k:
        2*w_k'w - ||w_k||^2 >= c
   Every iterate stays feasible for the ORIGINAL constraint and the objective never
   gets worse. Each iteration is a convex QP solved with CVXPY.

2. 'relaxation' - drop the non-linear constraint (keep only the weight cap).
"""
import numpy as np
import cvxpy as cp
from convex_model import build_problem, portfolio_stats
from nonconvex_model import max_concentration


def _greedy_start(mu, max_weight):
    """Most concentrated feasible portfolio: fill the best assets up to the cap."""
    w = np.zeros(len(mu))
    left = 1.0
    for i in np.argsort(-mu):
        w[i] = min(max_weight, left)
        left -= w[i]
        if left <= 1e-12:
            break
    return w


def solve_restored_relaxation(mu, Sigma, gamma=5.0, max_weight=1.0):
    problem, w = build_problem(mu, Sigma, gamma, max_weight)
    problem.solve()
    wv = np.clip(w.value, 0, None)
    wv /= wv.sum()
    ret, risk = portfolio_stats(wv, mu, Sigma)
    return {"name": "Restored (Convex)", "weights": wv, "return": ret, "risk": risk,
            "status": "convex relaxation (constraint dropped)", "global_optimum": True}


def solve_restored_approximation(mu, Sigma, gamma=5.0, c=0.4, max_weight=1.0,
                                 w_init=None, iters=25, tol=1e-9):
    n = len(mu)
    if c > max_concentration(n, max_weight) + 1e-9:
        raise ValueError("Infeasible concentration level for this weight cap.")
    w_k = np.array(w_init if w_init is not None else _greedy_start(mu, max_weight), float)
    if w_k @ w_k < c - 1e-9:                       # need a feasible starting point
        w_k = _greedy_start(mu, max_weight)

    w = cp.Variable(n)
    wk = cp.Parameter(n)
    wk.value = w_k
    problem = cp.Problem(
        cp.Minimize(gamma * cp.quad_form(w, cp.psd_wrap(Sigma)) - mu @ w),
        [cp.sum(w) == 1, w >= 0, w <= max_weight,
         2 * wk @ w - cp.sum_squares(wk) >= c],         # affine -> convex
    )
    prev = np.inf
    for _ in range(iters):
        problem.solve()
        if w.value is None:
            break
        w_k = np.clip(w.value, 0, None)
        w_k /= w_k.sum()
        wk.value = w_k
        obj = gamma * w_k @ Sigma @ w_k - mu @ w_k
        if abs(prev - obj) < tol:
            break
        prev = obj
    ret, risk = portfolio_stats(w_k, mu, Sigma)
    return {"name": "Restored (Convex)", "weights": w_k, "return": ret, "risk": risk,
            "status": "sequential convex approximation", "global_optimum": False}


def solve_restored(mu, Sigma, gamma=5.0, c=0.4, max_weight=1.0, method="approximation", w_init=None):
    if method == "relaxation":
        return solve_restored_relaxation(mu, Sigma, gamma, max_weight)
    return solve_restored_approximation(mu, Sigma, gamma, c, max_weight, w_init)


def frontier_restored(mu, Sigma, gammas, c, max_weight=1.0, method="approximation"):
    risks, rets = [], []
    for g in gammas:
        try:
            r = solve_restored(mu, Sigma, g, c, max_weight, method)
            risks.append(r["risk"])
            rets.append(r["return"])
        except ValueError:
            pass
    return np.array(risks), np.array(rets)


if __name__ == "__main__":
    from data_loader import load_prices, get_statistics
    prices, _ = load_prices()
    mu, Sigma = get_statistics(prices)
    for m in ("approximation", "relaxation"):
        r = solve_restored(mu, Sigma, 5.0, 0.4, 1.0, m)
        print(m, np.round(r["weights"], 3), "ret %.3f risk %.3f" % (r["return"], r["risk"]))
