"""
FILE 6/6 - gui_app.py   (RUN THIS FILE:  python gui_app.py)
===========================================================
Task 6: Visualization + the Tkinter GUI that ties all the files together.

Part A - plotting functions (Matplotlib):
    * stock trends + correlation heatmap
    * allocations of the three cases
    * risk-return curves of the three cases (Original / Non-convex / Restored)
    * cumulative historical performance of the three portfolios
Part B - the GUI (Tkinter) with controls and tabs.
"""
import os
import numpy as np
import pandas as pd
import matplotlib

from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap
from matplotlib.patches import Polygon

from data_loader import load_prices, load_prices_from_csv, get_statistics, compute_returns, DEFAULT_TICKERS
from convex_model import solve_convex, efficient_frontier
from nonconvex_model import solve_nonconvex, frontier_nonconvex
from restored_model import solve_restored, frontier_restored
from convexity_analysis import full_report, convex_hull_analysis

COLORS = {"Original (Convex)": "#1f77b4", "Non-Convex": "#d62728", "Restored (Convex)": "#2ca02c"}


# ======================================================================
# PART A - VISUALISATION
# ======================================================================
def plot_trends(prices):
    fig = Figure(figsize=(10, 5), dpi=100)
    ax1 = fig.add_subplot(1, 2, 1)
    (prices / prices.iloc[0]).plot(ax=ax1, lw=1.2)
    ax1.set_title("Stock price trends (normalised to 1)")
    ax1.set_ylabel("Price / first price")
    ax1.legend(fontsize=7, ncol=2)
    ax1.grid(alpha=0.3)

    ax2 = fig.add_subplot(1, 2, 2)
    corr = compute_returns(prices).corr()
    im = ax2.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax2.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right", fontsize=8)
    ax2.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax2.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
    ax2.set_title("Return correlation")
    fig.colorbar(im, ax=ax2, fraction=0.046)
    fig.tight_layout()
    return fig


def plot_allocations(results, tickers):
    fig = Figure(figsize=(10, 5), dpi=100)
    ax = fig.add_subplot(111)
    x = np.arange(len(tickers))
    wd = 0.27
    for k, r in enumerate(results):
        ax.bar(x + (k - 1) * wd, r["weights"] * 100, wd, label=r["name"], color=COLORS[r["name"]])
    ax.set_xticks(x, tickers)
    ax.set_ylabel("Weight (%)")
    ax.set_title("Portfolio allocation in the three cases")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_risk_return(frontiers, results, mu, Sigma, tickers):
    """frontiers: {name: (risks, returns)}; results: list of solved portfolios."""
    fig = Figure(figsize=(10, 5.5), dpi=100)
    ax = fig.add_subplot(111)
    for name, (rk, rt) in frontiers.items():
        if len(rk):
            order = np.argsort(rk)
            style = {"Original (Convex)": ("-", 2.0), "Non-Convex": ("--", 4.0), "Restored (Convex)": (":", 2.5)}[name]
            ax.plot(rk[order] * 100, rt[order] * 100, style[0], lw=style[1], color=COLORS[name],
                    label=f"{name} frontier")
    for r in results:
        ax.scatter(r["risk"] * 100, r["return"] * 100, s=110, color=COLORS[r["name"]],
                   edgecolor="black", zorder=5)
    ax.scatter(np.sqrt(np.diag(Sigma)) * 100, mu * 100, marker="x", color="gray", label="Individual stocks")
    for t, s, m in zip(tickers, np.sqrt(np.diag(Sigma)), mu):
        ax.annotate(t, (s * 100, m * 100), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Risk (annual std. dev., %)")
    ax.set_ylabel("Expected return (annual, %)")
    ax.set_title("Risk-return trade-off: Original vs Non-convex vs Restored")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_performance(prices, results):
    rets = compute_returns(prices)
    fig = Figure(figsize=(10, 5), dpi=100)
    ax = fig.add_subplot(111)
    for r in results:
        ax.plot((1 + rets.values @ r["weights"]).cumprod(), color=COLORS[r["name"]], label=r["name"], lw=1.6)
    ax.set_title("Cumulative growth of 1 unit invested (historical, in-sample)")
    ax.set_xlabel("Trading days")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def _tri_xy(w):
    """Barycentric (w1,w2,w3) -> 2-D coordinates inside an equilateral triangle."""
    w = np.atleast_2d(w)
    return w[:, 1] + 0.5 * w[:, 2], (np.sqrt(3) / 2) * w[:, 2]


def plot_feasible_sets(mu, Sigma, tickers, gamma, c, cap, w_ref):
    """
    Objective function + feasible set on a 3-stock slice of the problem
    (the 3 stocks with the largest weights in the non-convex solution).
    Left: original (convex)  Middle: non-convex  Right: restored (convex).
    """
    idx = np.sort(np.argsort(-np.asarray(w_ref))[:3])
    mu3, S3, names = mu[idx], Sigma[np.ix_(idx, idx)], [tickers[i] for i in idx]
    cap3 = cap if cap * 3 > 1 + 1e-9 else 1.0

    n = 260
    gx, gy = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, np.sqrt(3) / 2, n))
    w3 = gy / (np.sqrt(3) / 2)
    w2 = gx - 0.5 * w3
    w1 = 1 - w2 - w3
    W = np.stack([w1, w2, w3], axis=-1)
    tri = (W >= 0).all(-1) & (W <= cap3 + 1e-9).all(-1)
    F = gamma * np.einsum("...i,ij,...j->...", W, S3, W) - W @ mu3
    sumsq = (W ** 2).sum(-1)

    # solve the 3-stock sub-problems for the markers and the tangent point
    sols = {}
    try:
        sols["orig"] = solve_convex(mu3, S3, gamma, cap3)["weights"]
        sols["nc"] = solve_nonconvex(mu3, S3, gamma, c, cap3)["weights"]
        sols["res"] = solve_restored(mu3, S3, gamma, c, cap3, "approximation", w_init=sols["nc"])["weights"]
    except ValueError:
        pass
    wk = sols.get("res", np.array([1.0, 0.0, 0.0]))
    tangent_ok = 2 * (W @ wk) - wk @ wk >= c

    panels = [("1) Original - feasible set is convex", tri, "orig", "Original (Convex)"),
              (f"2) Non-convex - hole where sum(w^2) < {c:.2f}", tri & (sumsq >= c), "nc", "Non-Convex"),
              ("3) Restored - tangent cut keeps it convex", tri & tangent_ok, "res", "Restored (Convex)")]
    fig = Figure(figsize=(13, 4.8), dpi=100)
    corners = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
    for k, (title, feas, key, cname) in enumerate(panels):
        ax = fig.add_subplot(1, 3, k + 1)
        ax.pcolormesh(gx, gy, np.ma.masked_where(~feas, F), cmap="viridis", shading="auto")
        ax.pcolormesh(gx, gy, np.ma.masked_where(~(tri & ~feas), np.ones_like(F)),
                      cmap=ListedColormap(["#ffb3b3"]), shading="auto")
        ax.contour(gx, gy, np.ma.masked_where(~tri, F), levels=12, colors="white", linewidths=0.5, alpha=0.8)
        ax.add_patch(Polygon(corners, closed=True, fill=False, ec="black", lw=1.2))
        if k == 2:
            ax.contour(gx, gy, 2 * (W @ wk) - wk @ wk - c, levels=[0], colors="black", linewidths=1.5, linestyles="--")
        if key in sols:
            px, py = _tri_xy(sols[key])
            ax.scatter(px, py, s=90, color=COLORS[cname], edgecolor="black", zorder=5, label="optimum")
            ax.legend(loc="upper right", fontsize=7)
        for (cx, cy), nm in zip(corners, names):
            ax.text(cx, cy - 0.05 if cy == 0 else cy + 0.02, nm, ha="center", fontsize=9, fontweight="bold")
        ax.set_title(title, fontsize=9, pad=16)
        ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("Objective function (colour + contours) and feasible set on a 3-stock slice "
                 "(pink = infeasible)", fontsize=10)
    fig.tight_layout()
    return fig


def plot_dataset_hull(h, tickers, c):
    """Convex hull of the dataset: stocks (left) and feasible portfolios of both models (right)."""
    fig = Figure(figsize=(12, 5.2), dpi=100)
    ax = fig.add_subplot(1, 2, 1)
    P, hv = h["stock_pts"], h["stock_hull"]
    ax.add_patch(Polygon(P[hv], closed=True, fill=True, alpha=0.15, color="tab:blue"))
    ax.plot(*np.vstack([P[hv], P[hv[0]]]).T, "-", color="tab:blue", lw=1.5, label="convex hull")
    ax.scatter(P[:, 0], P[:, 1], color="black", zorder=3)
    ax.scatter(P[hv, 0], P[hv, 1], color="tab:blue", s=70, zorder=4, label="hull vertices")
    for t, (x, y) in zip(tickers, P):
        ax.annotate(t, (x, y), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Risk (%)"); ax.set_ylabel("Expected return (%)")
    ax.set_title("Dataset: stocks and their convex hull"); ax.legend(); ax.grid(alpha=0.3)

    ax = fig.add_subplot(1, 2, 2)
    S, m = h["samples"], h["feasible_mask"]
    ax.scatter(S[~m, 0], S[~m, 1], s=4, color="#bbbbbb", label=f"removed by sum(w^2) >= {c:.2f}")
    ax.scatter(S[m, 0], S[m, 1], s=4, color="tab:red", label="feasible in non-convex model")
    ha = S[h["hull_all"]]
    ax.plot(*np.vstack([ha, ha[0]]).T, "-", color="tab:blue", lw=2, label="hull: original (convex)")
    if h["hull_nc"] is not None:
        hn = S[h["hull_nc"]]
        ax.plot(*np.vstack([hn, hn[0]]).T, "--", color="tab:red", lw=2, label="hull: non-convex set")
    ax.set_xlabel("Risk (%)"); ax.set_ylabel("Expected return (%)")
    ax.set_title("Random portfolios: feasible region vs its hull"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def results_text(results, tickers, source, c, gamma, cap):
    L = [f"Data source : {source}", f"gamma={gamma}   min-concentration c={c}   max weight={cap}", ""]
    header = f"{'Asset':8s}" + "".join(f"{r['name']:>20s}" for r in results)
    L += [header, "-" * len(header)]
    for i, t in enumerate(tickers):
        L.append(f"{t:8s}" + "".join(f"{r['weights'][i]:>19.2%} " for r in results))
    L.append("-" * len(header))
    L.append(f"{'Return':8s}" + "".join(f"{r['return']:>19.2%} " for r in results))
    L.append(f"{'Risk':8s}" + "".join(f"{r['risk']:>19.2%} " for r in results))
    L.append(f"{'Sharpe':8s}" + "".join(f"{r['return'] / r['risk']:>20.2f}" for r in results))
    L.append("")
    for r in results:
        L.append(f"{r['name']:20s}: {r['status']}  (global optimum guaranteed: {r['global_optimum']})")
    return "\n".join(L)


def run_analysis(prices, gamma, c, cap, method):
    """Runs the whole pipeline (no GUI needed). Returns a dict with everything."""
    mu, Sigma = get_statistics(prices)
    gammas = np.logspace(-2, 2, 25)
    r1 = solve_convex(mu, Sigma, gamma, cap)
    r2 = solve_nonconvex(mu, Sigma, gamma, c, cap)
    r3 = solve_restored(mu, Sigma, gamma, c, cap, method, w_init=r2["weights"])
    fronts = {
        r1["name"]: efficient_frontier(mu, Sigma, gammas, cap),
        r2["name"]: frontier_nonconvex(mu, Sigma, gammas, c, cap),
        r3["name"]: frontier_restored(mu, Sigma, gammas, c, cap, method),
    }
    hull = convex_hull_analysis(mu, Sigma, list(prices.columns), c)
    return {"mu": mu, "Sigma": Sigma, "results": [r1, r2, r3], "fronts": fronts, "hull": hull}


# ======================================================================
# PART B - TKINTER GUI
# ======================================================================
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from tkinter.scrolledtext import ScrolledText
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk


class App(tk.Tk):
    TABS = ["Market Data", "Feasible Sets", "Dataset Hull", "Allocations", "Risk-Return", "Performance", "Results", "Convexity"]

    def __init__(self):
        super().__init__()
        self.title("Portfolio Optimization - Convex vs Non-Convex (CVXPY)")
        self.geometry("1300x800")
        self.prices, self.source, self.csv_path, self.figs = None, "", None, {}

        self.v_tickers = tk.StringVar(value=",".join(DEFAULT_TICKERS))
        self.v_start = tk.StringVar(value="2022-01-01")
        self.v_end = tk.StringVar(value=str(pd.Timestamp.today().date()))
        # Model parameters are fixed defaults (no widgets): gamma=5, c=0.4, cap=1.0
        self.v_gamma = tk.DoubleVar(value=5.0)
        self.v_c = tk.DoubleVar(value=0.40)
        self.v_cap = tk.DoubleVar(value=1.0)
        self.v_method = tk.StringVar(value="approximation")
        self.v_status = tk.StringVar(value="Load data, then press 'Run Analysis'.")
        self._build_controls()
        self._build_tabs()

    # ---------- layout ----------
    def _build_controls(self):
        f = ttk.Frame(self, padding=10)
        f.pack(side="left", fill="y")
        ttk.Label(f, text="1) DATA", font=("Arial", 11, "bold")).pack(anchor="w")
        ttk.Label(f, text="Tickers (comma separated)").pack(anchor="w")
        ttk.Entry(f, textvariable=self.v_tickers, width=34).pack(anchor="w")
        row = ttk.Frame(f); row.pack(anchor="w", pady=3)
        ttk.Label(row, text="Start").grid(row=0, column=0); ttk.Entry(row, textvariable=self.v_start, width=11).grid(row=0, column=1)
        ttk.Label(row, text=" End").grid(row=0, column=2); ttk.Entry(row, textvariable=self.v_end, width=11).grid(row=0, column=3)
        ttk.Button(f, text="Load from Yahoo Finance", command=self.load_data).pack(fill="x", pady=2)
        ttk.Button(f, text="Load from CSV file...", command=self.load_csv).pack(fill="x", pady=2)

        ttk.Separator(f).pack(fill="x", pady=8)
        ttk.Button(f, text="RUN ANALYSIS", command=self.run).pack(fill="x", pady=2, ipady=6)
        ttk.Button(f, text="Save figures (PNG)...", command=self.save_figs).pack(fill="x", pady=2)
        ttk.Label(f, textvariable=self.v_status, wraplength=250, foreground="#444").pack(anchor="w", pady=10)

    def _build_tabs(self):
        self.nb = ttk.Notebook(self)
        self.nb.pack(side="right", fill="both", expand=True, padx=5, pady=5)
        self.tab = {}
        for name in self.TABS:
            fr = ttk.Frame(self.nb)
            self.nb.add(fr, text=name)
            self.tab[name] = fr
        self.txt_results = ScrolledText(self.tab["Results"], font=("Consolas", 10))
        self.txt_results.pack(fill="both", expand=True)
        self.txt_conv = ScrolledText(self.tab["Convexity"], font=("Consolas", 10))
        self.txt_conv.pack(fill="both", expand=True)
        self.txt_results.config(state="disabled")   # read-only (no editing by mistake)
        self.txt_conv.config(state="disabled")

    def show_fig(self, tab, fig):
        for child in self.tab[tab].winfo_children():
            child.destroy()
        self.figs[tab] = fig
        canvas = FigureCanvasTkAgg(fig, master=self.tab[tab])
        bar = NavigationToolbar2Tk(canvas, self.tab[tab])
        bar.update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()

    # ---------- actions ----------
    def _busy(self, msg):
        self.v_status.set(msg); self.config(cursor="watch"); self.update_idletasks()

    def _done(self):
        self.config(cursor="")

    def load_data(self):
        try:
            self._busy("Loading data...")
            tickers = [t for t in self.v_tickers.get().split(",") if t.strip()]
            if len(tickers) < 2:
                raise ValueError("Enter at least 2 tickers.")
            # tries Yahoo first, then the real-data cache, then a synthetic fallback
            self.prices, self.source = load_prices(tickers, self.v_start.get(), self.v_end.get())
            self.v_status.set(f"Loaded {self.prices.shape[1]} stocks, {len(self.prices)} days.\n{self.source}")
            self.show_fig("Market Data", plot_trends(self.prices))
            if self.source.startswith("SYNTHETIC"):
                messagebox.showwarning(
                    "Data is NOT real",
                    "Yahoo Finance could not be reached and no usable cache was found, "
                    "so the app generated RANDOM sample data. The numbers are not real.\n\n"
                    "Fix: connect to the internet and update yfinance:\n"
                    "    python -m pip install -U yfinance\n"
                    "then press 'Load from Yahoo Finance' again.")
        except Exception as e:
            messagebox.showerror("Data error", str(e))
        finally:
            self._done()

    def load_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            self.prices = load_prices_from_csv(path)
            self.source = f"CSV file: {os.path.basename(path)}"
            self.v_tickers.set(",".join(self.prices.columns))
            self.v_status.set(f"Loaded {self.prices.shape[1]} stocks, {len(self.prices)} days.\n{self.source}")
            self.show_fig("Market Data", plot_trends(self.prices))
        except Exception as e:
            messagebox.showerror("CSV error", str(e))

    def run(self):
        try:
            if self.prices is None:
                self.load_data()
                if self.prices is None:
                    return
            self._busy("Solving the three models...")
            g, c, cap, m = self.v_gamma.get(), self.v_c.get(), self.v_cap.get(), self.v_method.get()
            out = run_analysis(self.prices, g, c, cap, m)
            tickers = list(self.prices.columns)
            self.show_fig("Feasible Sets", plot_feasible_sets(out["mu"], out["Sigma"], tickers, g, c, cap,
                                                              out["results"][1]["weights"]))
            self.show_fig("Dataset Hull", plot_dataset_hull(out["hull"], tickers, c))
            self.show_fig("Allocations", plot_allocations(out["results"], tickers))
            self.show_fig("Risk-Return", plot_risk_return(out["fronts"], out["results"], out["mu"], out["Sigma"], tickers))
            self.show_fig("Performance", plot_performance(self.prices, out["results"]))
            # the two text tabs are read-only: unlock, fill, lock again
            for box, text in ((self.txt_results, results_text(out["results"], tickers, self.source, c, g, cap)),
                              (self.txt_conv, full_report(out["mu"], out["Sigma"], g, c, cap, tickers))):
                box.config(state="normal")
                box.delete("1.0", "end")
                box.insert("end", text)
                box.config(state="disabled")
            self.nb.select(self.tab["Risk-Return"])
            self.v_status.set("Done. Check each tab.")
        except Exception as e:
            messagebox.showerror("Analysis error", str(e))
            self.v_status.set("Error: " + str(e))
        finally:
            self._done()

    def save_figs(self):
        if not self.figs:
            messagebox.showinfo("Nothing to save", "Run the analysis first.")
            return
        folder = filedialog.askdirectory()
        if folder:
            for name, fig in self.figs.items():
                fig.savefig(os.path.join(folder, name.replace(" ", "_").lower() + ".png"), dpi=150)
            messagebox.showinfo("Saved", f"{len(self.figs)} figures saved in\n{folder}")


if __name__ == "__main__":
    App().mainloop()
