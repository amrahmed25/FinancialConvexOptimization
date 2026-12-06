# Financial Data Analysis - Convex vs Non-Convex Portfolio Optimization

Run:  pip install -r requirements.txt   then   python gui_app.py

| # | File | Task | Owner |
|---|------|------|-------|
| 1 | data_loader.py        | Task 1 - real dataset (Yahoo Finance / CSV), returns, mu, Sigma | |
| 2 | convex_model.py       | Task 2 - Markowitz model with CVXPY (objective, constraints, solve) | |
| 3 | convexity_analysis.py | Task 3 - convexity check + mathematical justification | |
| 4 | nonconvex_model.py    | Task 4 - add non-linear constraint sum(w^2) >= c (non-convex) | |
| 5 | restored_model.py     | Task 5 - restore convexity (tangent approximation / relaxation) | |
| 6 | gui_app.py            | Task 6 - Matplotlib plots + Tkinter GUI (main file) | |

Every file can also be run alone (python data_loader.py, ...) for a quick demo.
Dependency order: 1 -> 2 -> 4 -> 3 / 5 -> 6

## Evaluation criteria -> where it is covered
| Criterion | Where |
|---|---|
| CVXPY problem + objective + constraints (3) | convex_model.py |
| Check convexity of function: handwritten (1) | write it by hand from the "Convexity" tab text |
| Check convexity of function: DCP + second derivative (2) | convexity_analysis.py (Hessian eigenvalues + is_dcp) |
| Check convexity of dataset: convex hull (2) | convexity_analysis.py (convex_hull_analysis) + "Dataset Hull" tab |
| Plot objective + dataset, make non-convex, visualize (4) | "Feasible Sets", "Dataset Hull", "Risk-Return" tabs |
| Restore convexity and visualize again (2) | restored_model.py + same tabs (3rd panel / green curve) |
| Documentation (3) | report/presentation (use the Convexity + Results tabs) |
