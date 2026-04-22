"""
alpaca_fetcher.py - Production-grade data fetcher using Alpaca Markets API.
Downloads 1-minute bars for ETFs and saves in partitioned parquet format.
"""
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- CONFIGURATION ---
ALPACA_API_KEY = "PKOURSVLQGSLWYBNNZCNPF4IQH"      # Replace with PK...
ALPACA_SECRET_KEY = "HnbyEACHqxptxji4VTJSEmRnCxNzfkMMSRfydj6gCvEW"   # Replace with SK...

# Load tickers from config.yaml
with open("config.yaml") as f:
    config = yaml.safe_load(f)

TICKERS = config["tickers"]
RAW_DIR = Path(config["data"]["raw_dir"])
LOOKBACK_DAYS = 365  # 1 year of 1-minute data

# Alpaca client
client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)


def fetch_and_save(ticker: str) -> None:
    """Download 1-minute bars for a ticker and save as partitioned parquet."""
    end = datetime.now()
    start = end - timedelta(days=LOOKBACK_DAYS)

    logger.info(f"Fetching {ticker} from {start.date()} to {end.date()}")

    all_bars = []
    current_start = start

    # Alpaca limits 10000 bars per request; we paginate by 30-day chunks
    while current_start < end:
        chunk_end = min(current_start + timedelta(days=30), end)

        request = StockBarsRequest(
            symbol_or_symbols=[ticker],
            timeframe=TimeFrame(1, TimeFrameUnit.Minute),
            start=current_start,
            end=chunk_end,
            limit=10000,
        )

        try:
            bars = client.get_stock_bars(request)
            if bars.data:
                df = bars.df
                if not df.empty:
                    all_bars.append(df)
        except Exception as e:
            logger.warning(f"Error fetching {ticker} chunk {current_start}: {e}")

        current_start = chunk_end
        time.sleep(0.2)  # Be polite to API

    if not all_bars:
        logger.error(f"No data retrieved for {ticker}")
        return

    combined = pd.concat(all_bars)
    combined = combined[~combined.index.duplicated(keep="last")]
    combined.sort_index(inplace=True)

    # Alpaca returns MultiIndex (symbol, timestamp). Extract timestamp level.
    if isinstance(combined.index, pd.MultiIndex):
        combined.index = combined.index.get_level_values('timestamp')
    
    # Ensure index is DatetimeIndex
    combined.index = pd.to_datetime(combined.index)
    combined.index.name = 'timestamp'

    # Save partitioned by ticker and date
    for date, group in combined.groupby(combined.index.date):
        date_str = str(date)
        part_dir = RAW_DIR / f"ticker={ticker}" / f"date={date_str}"
        part_dir.mkdir(parents=True, exist_ok=True)
        group.to_parquet(part_dir / "data.parquet")

    unique_days = len(set(combined.index.date))
    logger.info(f"Saved {ticker}: {len(combined)} bars, {unique_days} days")

if __name__ == "__main__":
    for t in TICKERS:
        fetch_and_save(t)
        time.sleep(1)  # Avoid hitting rate limits between tickers
    logger.info("All data fetched successfully.")
