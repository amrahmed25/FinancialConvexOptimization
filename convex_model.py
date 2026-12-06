"""
FILE 2/6 - convex_model.py
==========================
Task 2: "Set up a financial model" with CVXPY  (the ORIGINAL CONVEX case).

Markowitz mean-variance portfolio:

    minimize     gamma * w' Sigma w  -  mu' w        (risk  -  return)
    subject to   sum(w) = 1                           (fully invested)
                 w >= 0                               (no short selling)
                 w <= max_weight                      (position cap)

Used by: convexity_analysis.py, nonconvex_model.py, restored_model.py, gui_app.py
"""
import numpy as np
import cvxpy as cp


def portfolio_stats(w, mu, Sigma):
    """Return (expected return, risk = standard deviation) of weights w."""
    w = np.asarray(w, dtype=float)
    return float(mu @ w), float(np.sqrt(max(w @ Sigma @ w, 0.0)))


def build_problem(mu, Sigma, gamma=5.0, max_weight=1.0, long_only=True):
    """Formulate the problem (does not solve it). Returns (problem, weights_variable)."""
    n = len(mu)
    w = cp.Variable(n)
    expected_return = mu @ w
    risk = cp.quad_form(w, cp.psd_wrap(Sigma))            # w' Sigma w  (convex)
    objective = cp.Minimize(gamma * risk - expected_return)
    constraints = [cp.sum(w) == 1, w <= max_weight]
    if long_only:
        constraints.append(w >= 0)
    return cp.Problem(objective, constraints), w


def solve_convex(mu, Sigma, gamma=5.0, max_weight=1.0, long_only=True):
    """Solve the convex problem. Returns a result dict."""
    problem, w = build_problem(mu, Sigma, gamma, max_weight, long_only)
    problem.solve()
    if w.value is None:
        raise ValueError(f"Convex problem failed: status = {problem.status}")
    weights = np.clip(w.value, 0, None) if long_only else w.value
    weights = weights / weights.sum()
    ret, risk = portfolio_stats(weights, mu, Sigma)
    return {"name": "Original (Convex)", "weights": weights, "return": ret,
            "risk": risk, "status": problem.status, "global_optimum": True}


def efficient_frontier(mu, Sigma, gammas, max_weight=1.0):
    """Risk-return curve obtained by sweeping the risk-aversion parameter gamma."""
    n = len(mu)
    w = cp.Variable(n)
    g = cp.Parameter(nonneg=True)
    prob = cp.Problem(
        cp.Minimize(g * cp.quad_form(w, cp.psd_wrap(Sigma)) - mu @ w),
        [cp.sum(w) == 1, w >= 0, w <= max_weight],
    )
    risks, rets = [], []
    for gv in gammas:
        g.value = gv
        prob.solve()
        if w.value is not None:
            r, s = portfolio_stats(np.clip(w.value, 0, None), mu, Sigma)
            rets.append(r)
            risks.append(s)
    return np.array(risks), np.array(rets)


if __name__ == "__main__":
    from data_loader import load_prices, get_statistics, DEFAULT_TICKERS
    prices, src = load_prices()
    mu, Sigma = get_statistics(prices)
    res = solve_convex(mu, Sigma, gamma=5)
    print(src, "|", res["status"])
    for t, x in zip(prices.columns, res["weights"]):
        print(f"{t:6s} {x:7.2%}")
    print("return %.2f%%  risk %.2f%%" % (100 * res["return"], 100 * res["risk"]))
