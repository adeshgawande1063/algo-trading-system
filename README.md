# Algo Trading System

Machine learning based algorithmic trading system using Python and NIFTY50 market data.

---

## Overview

This project is an end-to-end AI-powered trading system designed for quantitative finance research and strategy development.

The system uses machine learning models, technical indicators, and risk management techniques to generate trading signals and simulate trades on NIFTY50 market data.

---

## Features

- Machine Learning based signal generation
- XGBoost prediction model
- Technical indicators:
  - RSI
  - SMA
  - EMA
  - Volatility
- ATR-based risk management
- Position sizing system
- Backtesting engine
- Live trading simulation
- Equity curve generation
- Trade logging system

---

## Tech Stack

- Python
- Pandas
- NumPy
- XGBoost
- Scikit-learn
- Matplotlib
- Joblib

---

## Project Structure

```bash
main.py                 # Main execution script
train_model.py          # ML model training
ml_model.py             # Prediction engine
features.py             # Feature engineering
decision_engine.py      # Buy/Sell/Hold logic
risk_manager.py         # Risk management system
techind.py              # Technical indicators
data_ingest.py          # Data loading
equity_curve.csv        # Backtesting results
live_sim_trades.csv     # Trade logs
