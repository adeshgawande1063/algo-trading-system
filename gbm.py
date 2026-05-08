# gbm.py
"""
GBM utilities for intraday expected move simulation.
- estimate_gbm_params(price_series, window)
- simulate_gbm_paths(...)
- expected_move_stats(...)
"""

import numpy as np
import pandas as pd

def estimate_gbm_params(price_series, window=None):
    """
    price_series: pandas Series or 1D array of recent prices.
    returns mu (mean log-return per step) and sigma (std of log-returns per step).
    """
    s = pd.Series(price_series).dropna()
    if window is not None and len(s) > window:
        s = s.iloc[-window:]
    r = np.log(s).diff().dropna()
    if len(r) < 2:
        return 0.0, 0.0
    mu = float(r.mean())
    sigma = float(r.std(ddof=1))
    return mu, sigma

def simulate_gbm_paths(S0, mu, sigma, dt, steps, n_sims=2000, seed=None):
    rng = np.random.RandomState(seed)
    Z = rng.randn(n_sims, steps)
    increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_paths = np.cumsum(increments, axis=1)
    price_paths = S0 * np.exp(log_paths)
    return price_paths

def expected_move_stats(S0, mu, sigma, horizon_steps=5, dt=1.0, sims=2000, seed=None):
    if sigma <= 0:
        return {"exp_move_pct": 0.0, "std_price": 0.0, "p95": S0, "p05": S0}
    paths = simulate_gbm_paths(S0, mu, sigma, dt, horizon_steps, n_sims=sims, seed=seed)
    final_prices = paths[:,-1]
    mean = float(final_prices.mean())
    std = float(final_prices.std())
    p95 = float(np.percentile(final_prices, 95))
    p05 = float(np.percentile(final_prices, 5))
    exp_move_pct = std / S0
    return {
        "mean_price": mean,
        "std_price": std,
        "exp_move_pct": exp_move_pct,
        "p95": p95,
        "p05": p05,
        "pct_up_95": (p95 - S0)/S0,
        "pct_down_95": (S0 - p05)/S0
    }

# quick demo
if __name__ == "__main__":
    import numpy as np
    S0 = 41000
    # synthetic recent series
    series = S0 + np.cumsum(np.random.randn(200))*2
    mu, sigma = estimate_gbm_params(series, window=200)
    print("mu,sigma:", mu, sigma)
    print(expected_move_stats(S0, mu, sigma, horizon_steps=5, dt=1, sims=500))
