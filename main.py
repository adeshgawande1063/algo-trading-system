import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from pathlib import Path

# ===============================
# CONFIG (TRADING RULES)
# ===============================
INITIAL_CAPITAL = 100_000
RISK_PER_TRADE = 0.01        # 1% per trade
MAX_DRAWDOWN = 0.20          # 20% max drawdown
ATR_MULTIPLIER = 1.5

UPPER_Q = 0.75               # top 25% confidence
LOWER_Q = 0.25               # bottom 25% confidence

# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv("Data/NIFTY50_all.csv", parse_dates=["Date"])
df.set_index("Date", inplace=True)

# Expected columns:
# Open, High, Low, Close, Volume

# ===============================
# FEATURE ENGINEERING
# ===============================
df["returns"] = df["Close"].pct_change()
df["sma_20"] = df["Close"].rolling(20).mean()
df["ema_20"] = df["Close"].ewm(span=20).mean()
df["volatility"] = df["returns"].rolling(20).std()

# -------- ATR --------
high_low = df["High"] - df["Low"]
high_close = np.abs(df["High"] - df["Close"].shift())
low_close = np.abs(df["Low"] - df["Close"].shift())

tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
df["ATR"] = tr.rolling(14).mean()

df.dropna(inplace=True)

# ===============================
# FEATURES
# ===============================
FEATURES = [
    "returns",
    "sma_20",
    "ema_20",
    "volatility"
]

X = df[FEATURES]
prices = df["Close"]
atr = df["ATR"]
dates = df.index

# ===============================
# LOAD XGBOOST BOOSTER
# ===============================
model_bundle = joblib.load("models/xgb_model.joblib")

if isinstance(model_bundle, dict):
    booster = model_bundle["model"]
else:
    booster = model_bundle

# Convert to DMatrix (REQUIRED for Booster)
dmat = xgb.DMatrix(X, feature_names=FEATURES)

# ===============================
# PREDICTIONS (PROBABILITIES)
# ===============================
# For binary classification, Booster.predict gives probabilities
probs = booster.predict(dmat)

upper_thr = np.quantile(probs, UPPER_Q)
lower_thr = np.quantile(probs, LOWER_Q)

print(f"Probability range: {probs.min():.3f} → {probs.max():.3f}")
print(f"BUY > {upper_thr:.3f} | SELL < {lower_thr:.3f}")

# ===============================
# BACKTEST STATE
# ===============================
capital = INITIAL_CAPITAL
peak_capital = INITIAL_CAPITAL

position = 0.0
entry_price = 0.0

equity_curve = []
trade_log = []
prob_log = []

# ===============================
# BACKTEST LOOP
# ===============================
for i in range(1, len(df)):
    price = prices.iloc[i]
    prob = probs[i]
    atr_val = atr.iloc[i]
    date = dates[i]

    prob_log.append({
        "date": date,
        "prob_up": prob,
        "close": price
    })

    # ---- Drawdown protection ----
    peak_capital = max(peak_capital, capital)
    if (peak_capital - capital) / peak_capital > MAX_DRAWDOWN:
        equity_curve.append(capital)
        continue

    # ---- Exit (1-day holding) ----
    if position != 0:
        pnl = position * (price - entry_price)
        capital += pnl

        trade_log.append({
            "date": date,
            "type": "EXIT",
            "price": price,
            "capital": capital
        })

        position = 0.0
        entry_price = 0.0

    # ---- Entry decision ----
    if prob > upper_thr:
        direction = 1
    elif prob < lower_thr:
        direction = -1
    else:
        direction = 0

    if direction != 0 and atr_val > 0:
        risk_amount = capital * RISK_PER_TRADE
        stop_distance = ATR_MULTIPLIER * atr_val
        qty = risk_amount / stop_distance

        position = direction * qty
        entry_price = price

        trade_log.append({
            "date": date,
            "type": "BUY" if direction == 1 else "SELL",
            "price": price,
            "qty": qty,
            "prob": prob
        })

    equity_curve.append(capital)

# ===============================
# SAVE OUTPUTS
# ===============================
Path("outputs").mkdir(exist_ok=True)

pd.DataFrame(equity_curve, columns=["equity"]).to_csv(
    "outputs/equity_curve.csv", index=False
)

pd.DataFrame(trade_log).to_csv(
    "outputs/trades.csv", index=False
)

pd.DataFrame(prob_log).to_csv(
    "outputs/probabilities.csv", index=False
)

# ===============================
# SUMMARY
# ===============================
print("=" * 40)
print("DAILY BACKTEST COMPLETE")
print(f"Final Capital: ₹{capital:,.2f}")
print(f"Trades Taken: {len(trade_log)//2}")
print("=" * 40)
