# data_ingest.py
"""
Data ingest module:
- load_historical_csv(path) returns pandas DataFrame with columns ['open','high','low','close','volume']
- simple generator simulate_live_from_history(df, start_index) yields one row per call (for testing)
- simple function to create 1-min OHLC from tick-like series (not needed if you have candle data)

This file is purposely light: in production you'll replace simulate_* with broker websocket adapter.
"""

import pandas as pd
import numpy as np
from typing import Generator, Tuple

def load_historical_csv(path: str, parse_dates=True) -> pd.DataFrame:
    """
    Load CSV with at least columns: timestamp, open, high, low, close, volume
    Returns DataFrame indexed by timestamp
    """
    df = pd.read_csv(path)
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp')
    else:
        # try common variants
        df.index = pd.to_datetime(df.iloc[:,0])
        df = df.iloc[:,1:]
    # Ensure required columns exist
    required = ['open','high','low','close']
    for c in required:
        if c not in df.columns:
            raise ValueError(f"CSV missing required column: {c}")
    return df

def simulate_live_from_history(candles_df: pd.DataFrame, start_idx: int = 0) -> Generator[Tuple[pd.Timestamp, dict], None, None]:
    """
    Generator that yields (timestamp, ohlc_row_dict) for each candle from start_idx.
    Useful for offline testing & replicable backtests.
    """
    n = len(candles_df)
    idx = start_idx
    while idx < n:
        row = candles_df.iloc[idx]
        ts = candles_df.index[idx]
        yield ts, {"open": float(row['open']), "high": float(row['high']), "low": float(row['low']), "close": float(row['close']), "volume": float(row.get('volume', 0))}
        idx += 1

def make_1min_ohlc_from_ticks(ticks_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert tick-level DataFrame with columns ['timestamp','price','volume'] into 1-min OHLC
    """
    df = ticks_df.copy()
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp')
    # resample per minute
    ohlc = df['price'].resample('1T').ohlc()
    vol = df['volume'].resample('1T').sum()
    out = ohlc.join(vol)
    out.columns = ['open','high','low','close','volume']
    out = out.dropna()
    return out

# ---------- quick demo ----------
if __name__ == "__main__":
    # create fake candles
    times = pd.date_range(end=pd.Timestamp.now(), periods=200, freq='T')
    price = 41000 + np.cumsum(np.random.randn(200))*2
    df = pd.DataFrame({'open': price, 'high': price+1, 'low': price-1, 'close': price, 'volume': np.random.randint(50,200,size=200)}, index=times)
    gen = simulate_live_from_history(df, start_idx=0)
    for i in range(5):
        ts, ohlc = next(gen)
        print(ts, ohlc)
