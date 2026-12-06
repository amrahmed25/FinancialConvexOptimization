"""
FILE 4/6 - nonconvex_model.py
=============================
Task 4: "Modify the model (non-convexity)".

We add a NON-LINEAR constraint on the stock allocation:

        sum_i w_i^2  >=  c        (minimum concentration / "conviction" constraint)

The feasible set becomes the part of the simplex OUTSIDE a ball -> non-convex.

Because CVXPY only accepts convex (DCP) problems, we
  * still build the CVXPY object to show that  is_dcp() == False,
  * solve it with SciPy's SLSQP from many random starting points (local solver).
"""
import numpy as np
import cvxpy as cp
from scipy.optimize import minimize
from convex_model import build_problem, portfolio_stats


def build_nonconvex_problem(mu, Sigma, gamma, c, max_weight=1.0):
    """CVXPY formulation of the modified problem (NOT DCP-compliant)."""
    problem, w = build_problem(mu, Sigma, gamma, max_weight)
    constraints = problem.constraints + [cp.sum_squares(w) >= c]
    return cp.Problem(problem.objective, constraints), w


def max_concentration(n, max_weight):
    """Largest possible sum(w^2) on the capped simplex (to detect infeasible c)."""
    full = int(np.floor(1.0 / max_weight))
    rest = 1.0 - full * max_weight
    return full * max_weight ** 2 + rest ** 2


def solve_nonconvex(mu, Sigma, gamma=5.0, c=0.4, max_weight=1.0, n_starts=25, seed=0):
    """Multi-start SLSQP. Returns a result dict (local optimum, not guaranteed global)."""
    n = len(mu)
    if c > max_concentration(n, max_weight) + 1e-9:
        raise ValueError(f"Infeasible: min concentration {c:.2f} is larger than the maximum "
                         f"possible {max_concentration(n, max_weight):.2f} for this weight cap.")
    rng = np.random.default_rng(seed)

    def f(w):
        return gamma * w @ Sigma @ w - mu @ w

    def grad(w):
        return 2 * gamma * Sigma @ w - mu

    cons = [
        {"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)},
        {"type": "ineq", "fun": lambda w: w @ w - c, "jac": lambda w: 2 * w},
    ]
    bounds = [(0.0, max_weight)] * n

    starts = [np.eye(n)[i] * 0.7 + 0.3 / n for i in range(n)]            # near-vertices
    starts += [rng.dirichlet(np.full(n, 0.3)) for _ in range(n_starts)]  # random sparse points
    best = None
    for x0 in starts:
        x0 = np.clip(x0, 0, max_weight)
        x0 /= x0.sum()
        res = minimize(f, x0, jac=grad, bounds=bounds, constraints=cons, method="SLSQP",
                       options={"maxiter": 300, "ftol": 1e-10})
        w = np.clip(res.x, 0, None)
        w /= w.sum()
        if res.success and w @ w >= c - 1e-6 and w.max() <= max_weight + 1e-6:
            if best is None or f(w) < f(best):
                best = w
    if best is None:
        raise ValueError("Non-convex solver found no feasible point.")
    ret, risk = portfolio_stats(best, mu, Sigma)
    return {"name": "Non-Convex", "weights": best, "return": ret, "risk": risk,
            "status": "local optimum (multi-start SLSQP)", "global_optimum": False}


def frontier_nonconvex(mu, Sigma, gammas, c, max_weight=1.0):
    risks, rets = [], []
    for g in gammas:
        try:
            r = solve_nonconvex(mu, Sigma, g, c, max_weight, n_starts=6)
            risks.append(r["risk"])
            rets.append(r["return"])
        except ValueError:
            pass
    return np.array(risks), np.array(rets)


if __name__ == "__main__":
    from data_loader import load_prices, get_statistics
    prices, _ = load_prices()
    mu, Sigma = get_statistics(prices)
    prob, _ = build_nonconvex_problem(mu, Sigma, 5.0, 0.4)
    print("is_dcp:", prob.is_dcp())
    r = solve_nonconvex(mu, Sigma, 5.0, 0.4)
    print(dict(zip(prices.columns, np.round(r["weights"], 3))))
    print("return %.2f%%  risk %.2f%%" % (100 * r["return"], 100 * r["risk"]))
