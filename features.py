# features.py
import pandas as pd
import numpy as np
from pathlib import Path

from techind import rsi, rolling_volatility

FEATURE_FILE = Path("models/feature_names.csv")


# =========================
# Load trained feature list
# =========================
def load_trained_features():
    df = pd.read_csv(FEATURE_FILE)
    if df.shape[1] == 1:
        return df.iloc[:, 0].tolist()
    for col in ["feature", "feature_name", "features"]:
        if col in df.columns:
            return df[col].tolist()
    raise ValueError("Unknown feature_names.csv format")


# =========================
# FAST Hurst approximation
# =========================
def fast_hurst(series):
    """
    Fast Hurst proxy using variance scaling.
    Much faster than polyfit version.
    """
    if len(series) < 20:
        return np.nan

    returns = np.diff(series)
    if returns.std() == 0:
        return 0.5

    return np.log(np.var(returns)) / np.log(len(returns))


# =========================
# FAST Permutation Entropy
# =========================
def fast_perm_entropy(series):
    """
    Simplified entropy proxy (fast).
    """
    if len(series) < 20:
        return np.nan

    hist, _ = np.histogram(series, bins=10, density=True)
    hist = hist[hist > 0]
    return -np.sum(hist * np.log(hist))


# =========================
# Feature builder
# =========================
def compute_features(df):

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float)

    feats = pd.DataFrame()
    feats["Date"] = df["Date"]

    # Returns
    feats["ret1"] = close.pct_change(1)
    feats["ret5"] = close.pct_change(5)

    # Moving averages
    feats["sma10"] = close.rolling(10).mean()
    feats["ema20"] = close.ewm(span=20, adjust=False).mean()

    # RSI
    feats["rsi14"] = rsi(close, 14)

    # Volatility
    feats["vol20"] = rolling_volatility(close, 20)

    # FAST chaos features
    feats["hurst"] = close.rolling(50).apply(fast_hurst, raw=True)
    feats["perm_ent"] = close.rolling(50).apply(fast_perm_entropy, raw=True)

    # Volume
    feats["Volume"] = volume

    feats = feats.dropna().reset_index(drop=True)

    # Lock features
    trained = load_trained_features()
    X = feats[trained].copy()

    return X, feats["Date"]
