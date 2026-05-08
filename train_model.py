# train_model.py
import os
import math
import pandas as pd
import numpy as np
from ml_model import MLModel                     # local file ml_model.py
from techind import rsi, rolling_volatility      # local file techind.py
from chaos import hurst_exponent, permutation_entropy  # local file chaos.py

DATA_FILE = "Data/nifty50_train.csv"   # your ingested Kaggle index file
OUT_MODEL = "models/xgb_model.joblib"
OUT_FEATURES = "models/feature_names.csv"


def make_labels(close_series, horizon=1):
    """Binary label: 1 if price at t+horizon > price at t, else 0"""
    return (close_series.shift(-horizon) > close_series).astype(int)


def compute_features(df):
    """
    Build a DataFrame of features aligned with df (which must contain 'Date','Open','High','Low','Close','Volume').
    Returns DataFrame with Date, Close and feature columns.
    """
    out = pd.DataFrame()
    out['Date'] = pd.to_datetime(df['Date'])
    out = out.sort_values('Date').reset_index(drop=True)

    close = df['Close'].astype(float).reset_index(drop=True)
    vol = df['Volume'].astype(float).reset_index(drop=True)

    # basic returns
    out['ret1'] = close.pct_change(1)
    out['ret5'] = close.pct_change(5)

    # moving averages
    out['sma10'] = close.rolling(window=10, min_periods=1).mean()
    out['ema20'] = close.ewm(span=20, adjust=False).mean()

    # rsi14 (uses techind.rsi)
    out['rsi14'] = rsi(close, window=14)

    # rolling volatility (returns std)
    out['vol20'] = rolling_volatility(close, window=20)

    # chaos features (hurst, permutation entropy) computed on a rolling window.
    # Hurst: use 200-sample window (or less when not available). For speed, compute only when enough samples.
    hurst_vals = []
    perm_vals = []
    n = len(close)
    for i in range(n):
        # choose window length (use up to last 200 samples)
        start = max(0, i - 199)
        window = close[start:i+1].values
        # Hurst - if too short return 0.5 (random)
        try:
            h = hurst_exponent(window) if len(window) >= 20 else 0.5
        except Exception:
            h = 0.5
        hurst_vals.append(float(h))
        # Permutation entropy - require reasonable length, use order=4 delay=1
        try:
            p = permutation_entropy(window, order=4, delay=1) if len(window) >= 6 else 0.0
        except Exception:
            p = 0.0
        perm_vals.append(float(p))

    out['hurst'] = hurst_vals
    out['perm_ent'] = perm_vals

    # volume
    out['Volume'] = vol

    # keep Close for label creation and alignment
    out['Close'] = close

    # final: drop rows with NaN in essential features (sma/vol/rsi require history)
    out = out.dropna(subset=['ret1', 'sma10', 'ema20', 'rsi14', 'vol20']).reset_index(drop=True)
    return out


def main():
    if not os.path.exists(DATA_FILE):
        print(f"[ERROR] data file not found: {DATA_FILE}")
        return

    # ensure output folder
    os.makedirs("models", exist_ok=True)

    print("Loading data:", DATA_FILE)
    df = pd.read_csv(DATA_FILE)

    # Basic sanity: require Date and Close
    if 'Date' not in df.columns or 'Close' not in df.columns:
        print("[ERROR] Input CSV must contain at least 'Date' and 'Close' columns.")
        return

    print("Computing features...")
    feat_df = compute_features(df)
    print("Total rows after feature construction:", len(feat_df))

    # Feature columns we want to use (same order as earlier runs)
    feature_cols = ['ret1', 'ret5', 'sma10', 'ema20', 'rsi14', 'vol20', 'hurst', 'perm_ent', 'Volume']

    # Ensure all feature columns exist
    missing = [c for c in feature_cols if c not in feat_df.columns]
    if missing:
        print("[ERROR] missing feature columns:", missing)
        return

    # Build label (next day direction)
    labels = make_labels(feat_df['Close'], horizon=1)

    # Align X and y: drop last row where label is NaN
    X = feat_df[feature_cols].iloc[:-1].values
    y = labels.iloc[:-1].values.astype(int)

    print("Built features:", feature_cols)
    print("Samples:", X.shape, "Positive-label ratio:", float(y.mean()))

    # Quick sanity
    if X.shape[0] < 200:
        print("[Warning] very few training samples:", X.shape[0])

    # Train XGBoost via your wrapper
    model = MLModel()
    stats = model.train(X, y, num_rounds=200, test_size=0.2, early_stop_rounds=20, verbose_eval=20)

    # Save model and feature names
    model.save(OUT_MODEL)
    pd.Series(feature_cols).to_csv(OUT_FEATURES, index=False, header=False)
    print(f"Training finished, saved model -> {OUT_MODEL}")
    print(f"Saved feature list -> {OUT_FEATURES}")


if __name__ == "__main__":
    main()
