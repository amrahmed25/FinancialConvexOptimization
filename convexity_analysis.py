"""
FILE 3/6 - convexity_analysis.py
================================
Task 3: "Determine convexity" - function AND dataset.

Function convexity
  * second-derivative (Hessian) test  : numerical eigenvalues + math explanation
  * CVXPY DCP rules                   : problem.is_dcp()
  * counter-example for the non-convex constraint
Dataset convexity
  * convex hull (scipy.spatial.ConvexHull) of the stocks' (risk, return) points
    and of random feasible portfolios in the original vs the non-convex model
"""
import numpy as np
from scipy.spatial import ConvexHull
from convex_model import build_problem
from nonconvex_model import build_nonconvex_problem


# ---------------------------------------------------------------- functions
def covariance_hessian_check(Sigma):
    """Second-derivative test: Hessian of w'Sigma w is 2*Sigma. All eigenvalues >= 0 <=> convex."""
    S = (Sigma + Sigma.T) / 2
    eig = np.linalg.eigvalsh(2 * S)
    return {"eigenvalues": eig, "min_eigenvalue": float(eig.min()),
            "is_psd": bool(eig.min() >= -1e-10)}


def dcp_report(problem):
    """CVXPY's verdict: DCP-compliant problems are convex."""
    return {
        "is_dcp": problem.is_dcp(),
        "objective_curvature": str(problem.objective.expr.curvature),
        "constraint_curvatures": [str(c.is_dcp()) for c in problem.constraints],
    }


def nonconvexity_counterexample(n, c):
    """
    For the constraint  ||w||^2 >= c  find feasible points whose average is infeasible.
    The k vertices e_1..e_k are feasible (||e_i||^2 = 1 >= c) but their average has
    ||.||^2 = 1/k < c as soon as k > 1/c.
    """
    k = int(np.floor(1.0 / c)) + 1
    if k > n:
        return None
    pts = [np.eye(n)[i] for i in range(k)]
    mid = np.mean(pts, axis=0)
    return {"k": k, "points": pts, "midpoint": mid,
            "feasible_values": [float(p @ p) for p in pts], "midpoint_value": float(mid @ mid)}


# ------------------------------------------------------------------ dataset
def convex_hull_analysis(mu, Sigma, tickers, c, n_samples=4000, seed=1):
    """
    Convex-hull test of the dataset, in the (risk, return) plane (values in %).
    * stocks      : which stocks are vertices of the hull (efficient "corner" stocks)
    * portfolios  : random long-only portfolios; those satisfying ||w||^2 >= c belong to
                    the non-convex model. Hulls of both clouds are returned.
    """
    n = len(mu)
    risk = np.sqrt(np.diag(Sigma))
    stock_pts = np.column_stack([risk * 100, mu * 100])
    hull = ConvexHull(stock_pts)

    rng = np.random.default_rng(seed)
    half = n_samples // 2
    W = np.vstack([rng.dirichlet(np.full(n, 0.3), half), rng.dirichlet(np.full(n, 1.0), n_samples - half)])
    rets = W @ mu
    rks = np.sqrt(np.einsum("ij,jk,ik->i", W, Sigma, W))
    P = np.column_stack([rks * 100, rets * 100])
    feas = (W ** 2).sum(axis=1) >= c

    hull_all = ConvexHull(P)
    hull_nc = ConvexHull(P[feas]) if feas.sum() > 3 else None
    return {
        "stock_pts": stock_pts, "stock_hull": hull.vertices, "stock_area": float(hull.volume),
        "on_hull": [tickers[i] for i in hull.vertices],
        "inside": [t for i, t in enumerate(tickers) if i not in set(hull.vertices)],
        "samples": P, "feasible_mask": feas,
        "hull_all": hull_all.vertices, "hull_nc": None if hull_nc is None else np.where(feas)[0][hull_nc.vertices],
        "n_feasible": int(feas.sum()), "n_samples": len(P),
    }


def hull_report_text(h, c):
    L = ["=" * 70, "DATASET CONVEXITY - CONVEX HULL", "=" * 70,
         "A set S is convex iff S equals its convex hull (every segment between",
         "two points of S stays in S). We compute the hull with scipy ConvexHull.",
         f"Stocks (risk, return): {len(h['stock_pts'])} points, hull has {len(h['on_hull'])} vertices:",
         "   on hull : " + ", ".join(h["on_hull"]),
         "   inside  : " + (", ".join(h["inside"]) if h["inside"] else "none"),
         f"   hull area = {h['stock_area']:.1f} (%^2)",
         "A finite set of distinct points is not a convex set; its hull is the smallest",
         "convex set containing it. Stocks inside the hull are dominated by mixtures of",
         "the hull stocks (diversification).",
         f"Random portfolios: {h['n_samples']} sampled; {h['n_feasible']} satisfy ||w||^2 >= {c:.2f}.",
         "Original model: all portfolios are feasible and every mixture of two portfolios",
         "is again a portfolio -> the feasible set is convex (it equals its hull).",
         "Non-convex model: the points of the hull that are not feasible are the 'holes'",
         "created by the constraint -> the set is NOT equal to its hull -> non-convex.", ""]
    return "\n".join(L)


# ------------------------------------------------------------------- report
def full_report(mu, Sigma, gamma, c, max_weight=1.0, tickers=None):
    n = len(mu)
    herm = covariance_hessian_check(Sigma)
    p_conv, _ = build_problem(mu, Sigma, gamma, max_weight)
    p_nonc, _ = build_nonconvex_problem(mu, Sigma, gamma, c, max_weight)
    d1, d2 = dcp_report(p_conv), dcp_report(p_nonc)
    cex = nonconvexity_counterexample(n, c)

    L = []
    L.append("=" * 70)
    L.append("CASE 1 - ORIGINAL MODEL: IS IT CONVEX?")
    L.append("=" * 70)
    L.append("Objective  f(w) = gamma * w'Sigma*w - mu'w")
    L.append(" * mu'w is linear (affine)  -> convex.")
    L.append(" * SECOND-DERIVATIVE TEST: Hessian of f is  H = 2*gamma*Sigma.")
    L.append("   For any direction z:  z'Hz = 2*gamma*Var(z'R) >= 0  (a variance),")
    L.append("   so H is positive semidefinite  ->  f is CONVEX.")
    L.append(f"   Numerical check - smallest eigenvalue of 2*Sigma = {herm['min_eigenvalue']:.3e}"
             f"  (PSD: {herm['is_psd']})")
    L.append("Constraints: sum(w)=1 (affine equality), 0<=w<=cap (affine inequalities)")
    L.append("  -> the feasible set is a polytope, which is a convex set.")
    L.append("Convex objective over a convex set  =>  CONVEX PROBLEM; any local")
    L.append("minimum is the global minimum.")
    L.append(f"CVXPY DCP check: is_dcp = {d1['is_dcp']}   (objective is {d1['objective_curvature']})")
    L.append("")
    L.append("=" * 70)
    L.append("CASE 2 - MODIFIED MODEL: IS IT CONVEX?")
    L.append("=" * 70)
    L.append(f"Added non-linear constraint:  sum(w_i^2) >= {c:.2f}   (minimum concentration)")
    L.append("Write it as  h(w) = c - ||w||^2 <= 0.  Second derivative: Hessian of h = -2*I,")
    L.append("which is NEGATIVE definite -> h is concave, not convex. A convex problem needs")
    L.append("h convex, so the feasible set {h <= 0} (the region OUTSIDE a ball) is NOT convex.")
    if cex:
        L.append(f"Counter-example: the {cex['k']} vertices e_1..e_{cex['k']} each satisfy "
                 f"||w||^2 = 1 >= {c:.2f},")
        L.append(f"but their average has ||w||^2 = 1/{cex['k']} = {cex['midpoint_value']:.3f} "
                 f"< {c:.2f}  ->  segment leaves the set.")
    L.append(f"CVXPY DCP check: is_dcp = {d2['is_dcp']}  -> CVXPY refuses to solve it as convex.")
    L.append("Consequence: local minima may exist; we use multi-start SLSQP (local solver)")
    L.append("and the result is NOT guaranteed globally optimal.")
    L.append("")
    L.append("=" * 70)
    L.append("CASE 3 - RESTORING CONVEXITY")
    L.append("=" * 70)
    L.append("Since g(w)=||w||^2 is convex, it lies above its tangent at any point w_k:")
    L.append("     ||w||^2  >=  2*w_k'w - ||w_k||^2")
    L.append(f"Replace the constraint by the AFFINE one  2*w_k'w - ||w_k||^2 >= {c:.2f}.")
    L.append("Its Hessian is 0 (affine -> convex). It implies the original constraint (inner")
    L.append("approximation), so every solution stays feasible. Re-linearise at the new point")
    L.append("and repeat (sequential convex programming); each step is a convex QP in CVXPY.")
    L.append("Alternative: simply drop the non-linear constraint (convex relaxation).")
    L.append("")
    if tickers is not None:
        L.append(hull_report_text(convex_hull_analysis(mu, Sigma, tickers, c), c))
    return "\n".join(L)


if __name__ == "__main__":
    from data_loader import load_prices, get_statistics
    prices, _ = load_prices()
    mu, Sigma = get_statistics(prices)
    print(full_report(mu, Sigma, 5.0, 0.4, 1.0, list(prices.columns)))
