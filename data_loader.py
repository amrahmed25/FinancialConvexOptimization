"""
FILE 1/6 - data_loader.py
=========================
Task 1: "Use a simple real dataset".

Responsibilities
----------------
* Download real daily stock prices (Yahoo Finance through `yfinance`).
* Or load them from a CSV file (first column = Date, other columns = tickers).
* Cache the download so the project also works offline.
* Compute daily returns, annualised mean returns (mu) and covariance (Sigma).

Used by: model files and gui_app.py
"""
import os
import numpy as np
import pandas as pd

DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "XOM", "JNJ", "KO"]
TRADING_DAYS = 252
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prices_cache.csv")


def load_prices_from_csv(path):
    """Read a CSV of prices: first column is the date, the others are tickers."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all").ffill().dropna()
    if df.shape[1] < 2:
        raise ValueError("CSV must contain at least 2 stock columns.")
    return df.sort_index()


def download_prices(tickers, start, end):
    """Download adjusted close prices from Yahoo Finance."""
    import yfinance as yf  # imported here so the rest works without it

    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame(tickers[0])
    data = data.dropna(how="all").ffill().dropna()
    if data.empty:
        raise ValueError("No data returned from Yahoo Finance.")
    return data[[t for t in tickers if t in data.columns]]


def generate_sample_prices(tickers, n_days=900, seed=42):
    """
    Offline fallback ONLY (synthetic correlated prices) so the app still runs
    without internet. The GUI clearly labels this source as synthetic.
    """
    rng = np.random.default_rng(seed)
    n = len(tickers)
    mu = rng.uniform(0.05, 0.22, n) / TRADING_DAYS
    vol = rng.uniform(0.16, 0.38, n) / np.sqrt(TRADING_DAYS)
    A = rng.normal(size=(n, n))
    corr = A @ A.T
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)
    corr = 0.5 * corr + 0.5 * np.eye(n) + 0.15  # keep it a valid positive correlation matrix
    np.fill_diagonal(corr, 1.0)
    L = np.linalg.cholesky(corr)
    rets = mu + (rng.normal(size=(n_days, n)) @ L.T) * vol
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    return pd.DataFrame(prices, index=idx, columns=tickers)


def load_prices(tickers=None, start="2022-01-01", end=None, csv_path=None, use_cache=True):
    """
    Returns (prices_dataframe, source_description).
    Order: CSV file -> cache -> Yahoo Finance -> synthetic fallback.
    """
    tickers = [t.strip().upper() for t in (tickers or DEFAULT_TICKERS) if t.strip()]
    end = end or str(pd.Timestamp.today().date())

    if csv_path:
        return load_prices_from_csv(csv_path), f"CSV file: {os.path.basename(csv_path)}"

    if use_cache and os.path.exists(CACHE_FILE):
        try:
            cached = load_prices_from_csv(CACHE_FILE)
            if set(tickers) == set(cached.columns):
                return cached[tickers], "Cached Yahoo Finance data"
        except Exception:
            pass

    try:
        prices = download_prices(tickers, start, end)
        prices.to_csv(CACHE_FILE)
        return prices, "Yahoo Finance (real data)"
    except Exception as exc:
        prices = generate_sample_prices(tickers)
        return prices, f"SYNTHETIC sample data (download failed: {type(exc).__name__})"


def compute_returns(prices):
    """Daily simple returns."""
    return prices.pct_change().dropna()


def get_statistics(prices):
    """Annualised expected returns (mu) and covariance matrix (Sigma) as numpy arrays."""
    rets = compute_returns(prices)
    mu = rets.mean().values * TRADING_DAYS
    Sigma = rets.cov().values * TRADING_DAYS
    Sigma = (Sigma + Sigma.T) / 2
    return mu, Sigma


if __name__ == "__main__":
    p, src = load_prices()
    print(src)
    print(p.tail())
    m, S = get_statistics(p)
    print("mu:", np.round(m, 3))
