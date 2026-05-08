# techind.py
import numpy as np
import pandas as pd

# =========================
# RSI
# =========================
def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """
    Relative Strength Index (RSI)
    """
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/window, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1/window, min_periods=window).mean()

    rs = avg_gain / (avg_loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    return rsi


# =========================
# Rolling Volatility
# =========================
def rolling_volatility(series: pd.Series, window: int = 20) -> pd.Series:
    """
    Rolling volatility (standard deviation of returns)
    """
    returns = series.pct_change()
    return returns.rolling(window=window, min_periods=window).std()


# =========================
# ATR (Average True Range)
# =========================
def atr(high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        window: int = 14) -> pd.Series:
    """
    Average True Range (ATR)
    """
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=window, min_periods=window).mean()
    return atr
