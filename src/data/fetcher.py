from __future__ import annotations

import time
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf
yf.set_tz_cache_location("custom/cache")
# Override default headers
yf.shared._USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
import yaml
from pydantic import field_validator
from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)


class FetcherSettings(BaseSettings):
    tickers: list[str]
    raw_data_dir: Path = Path("data/raw")
    config_path: Path = Path("config.yaml")
    interval: str = "1m"
    history_days: int = 365
    live_chunk_minutes: int = 10
    max_retries: int = 3
    backoff_base: float = 2.0

    @field_validator("tickers", mode="before")
    @classmethod
    def load_tickers_from_config(cls, v: list[str] | None, info) -> list[str]:
        if v:
            return v
        config_path = info.data.get("config_path", Path("config.yaml"))
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        return cfg["tickers"]

    model_config = {"arbitrary_types_allowed": True}


class ETFDataFetcher:
    def __init__(self, settings: FetcherSettings | None = None) -> None:
        self.settings = settings or FetcherSettings()
        self.settings.raw_data_dir.mkdir(parents=True, exist_ok=True)

    def _parquet_path(self, ticker: str, date: str) -> Path:
        partition = self.settings.raw_data_dir / f"ticker={ticker}" / f"date={date}"
        partition.mkdir(parents=True, exist_ok=True)
        return partition / "data.parquet"

    def _download_with_retry(
        self,
        ticker: str,
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        for attempt in range(self.settings.max_retries):
            try:
                df: pd.DataFrame = yf.download(
                    tickers=ticker,
                    start=start.strftime("%Y-%m-%d"),
                    end=end.strftime("%Y-%m-%d"),
                    interval=self.settings.interval,
                    auto_adjust=True,
                    progress=False,
                )
                if df.empty:
                    raise ValueError(f"Empty response for {ticker}")
                return df
            except Exception as exc:
                if attempt == self.settings.max_retries - 1:
                    raise
                sleep_seconds = (self.settings.backoff_base ** attempt) * 5
                logger.warning(
                    "Attempt %d/%d failed for %s (%s). Retrying in %.1fs.",
                    attempt + 1,
                    self.settings.max_retries,
                    ticker,
                    exc,
                    sleep_seconds,
                )
                time.sleep(sleep_seconds)

        raise RuntimeError(f"All retries exhausted for {ticker}")

    def _save_partitioned(self, ticker: str, df: pd.DataFrame) -> None:
        df = df.copy()
        if df.index.tz is not None:
            df.index = df.index.tz_convert("UTC")
        df.index.name = "timestamp"
        df["_date"] = df.index.normalize().strftime("%Y-%m-%d")

        for date_str, group in df.groupby("_date"):
            out = group.drop(columns=["_date"])
            path = self._parquet_path(ticker, str(date_str))
            if path.exists():
                existing = pd.read_parquet(path)
                combined = pd.concat([existing, out])
                combined = combined[~combined.index.duplicated(keep="last")]
                combined.sort_index(inplace=True)
                combined.to_parquet(path)
            else:
                out.to_parquet(path)

    def fetch_history(self, tickers: list[str] | None = None) -> dict[str, pd.DataFrame]:
        tickers = tickers or self.settings.tickers
        end = datetime.utcnow()
        start = end - timedelta(days=self.settings.history_days)
        results: dict[str, pd.DataFrame] = {}

        for ticker in tickers:
            import time
            time.sleep(2)
            logger.info("Fetching history for %s (%d days).", ticker, self.settings.history_days)
            df = self._download_with_retry(ticker, start, end)
            self._save_partitioned(ticker, df)
            results[ticker] = df

        return results

    def fetch_live_chunk(self, tickers: list[str] | None = None) -> dict[str, pd.DataFrame]:
        tickers = tickers or self.settings.tickers
        end = datetime.utcnow()
        start = end - timedelta(minutes=self.settings.live_chunk_minutes)
        results: dict[str, pd.DataFrame] = {}

        for ticker in tickers:
            logger.info("Fetching live chunk for %s (last %d min).", ticker, self.settings.live_chunk_minutes)
            df = self._download_with_retry(ticker, start, end)
            self._save_partitioned(ticker, df)
            results[ticker] = df

        return results

    def load_ticker(self, ticker: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        base = self.settings.raw_data_dir / f"ticker={ticker}"
        if not base.exists():
            raise FileNotFoundError(f"No data found for ticker {ticker} at {base}")

        frames: list[pd.DataFrame] = []
        for date_dir in sorted(base.iterdir()):
            parquet_file = date_dir / "data.parquet"
            if not parquet_file.exists():
                continue
            date_str = date_dir.name.split("=")[-1]
            if start and date_str < start:
                continue
            if end and date_str > end:
                continue
            frames.append(pd.read_parquet(parquet_file))

        if not frames:
            raise ValueError(f"No parquet files matched for {ticker} in range [{start}, {end}]")

        combined = pd.concat(frames)
        combined.sort_index(inplace=True)
        combined = combined[~combined.index.duplicated(keep="last")]
        return combined

if __name__ == "__main__":
    import logging
    import yaml
    logging.basicConfig(level=logging.INFO)
    
    # Load tickers directly from config to bypass the validator issue
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    
    settings = FetcherSettings(tickers=cfg["tickers"])
    fetcher = ETFDataFetcher(settings)
    fetcher.fetch_history()
