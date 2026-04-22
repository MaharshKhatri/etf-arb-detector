"""
run_backtest.py - Glue script to run the backtest with Alpaca data.
"""
from pathlib import Path
import pandas as pd
import yaml

from src.data.fetcher import ETFDataFetcher, FetcherSettings
from src.models.cointegration import CointegrationTester, ou_half_life
from src.models.backtest import PairTradeBacktester

# Load config
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

# Initialize fetcher with settings
settings = FetcherSettings(tickers=cfg["tickers"])
fetcher = ETFDataFetcher(settings)

# Pick first pair from config
pair = cfg["pairs"][0]  # SPY/IVV
print(f"Processing pair: {pair['ticker_1']} / {pair['ticker_2']}")

# Load data using fetcher's built-in loader
df1 = fetcher.load_ticker(pair["ticker_1"])
df2 = fetcher.load_ticker(pair["ticker_2"])

# Align on timestamp index
common_idx = df1.index.intersection(df2.index)
price1 = df1.loc[common_idx, "close"]
price2 = df2.loc[common_idx, "close"]

# Compute hedge ratio via OLS cointegration
tester = CointegrationTester()
result = tester.test(price1, price2)
hedge_ratio = result.hedge_ratio
print(f"Hedge ratio: {hedge_ratio:.4f}, p-value: {result.p_value:.4f}")

# Compute spread
spread = price1 - hedge_ratio * price2
spread.name = f"{pair['ticker_1']}/{pair['ticker_2']}"

# Compute half-life of mean reversion
hl = ou_half_life(spread)
print(f"Half-life: {hl:.2f} periods")

# Run backtest
bt = PairTradeBacktester(
    spread=spread,
    z_entry=pair.get("zscore_entry", 2.0),
    z_exit=pair.get("zscore_exit", 0.5),
)
trade_log = bt.run()

# Prepare trade log for dashboard
dashboard_df = trade_log.copy()
dashboard_df["date"] = dashboard_df["exit_time"]
dashboard_df["transaction_cost"] = (
    dashboard_df["pnl_gross"] - dashboard_df["pnl_net"]
).abs()
dashboard_df["symbol"] = f"{pair['ticker_1']}/{pair['ticker_2']}"

# Save results
Path("data/backtests").mkdir(exist_ok=True)
trade_log.to_csv("data/backtests/raw_trades.csv", index=False)
dashboard_df.to_csv("data/backtests/latest.csv", index=False)

# Print summary
print("\nBacktest Summary:")
print(f"Total Trades: {len(trade_log)}")
print(f"Total Net P&L: ${trade_log['pnl_net'].sum():.2f}")
print(f"Sharpe Ratio: {bt.sharpe_ratio():.2f}")
print(f"Max Drawdown: ${bt.max_drawdown():.2f}")
print("\nTrade log saved to data/backtests/latest.csv")
