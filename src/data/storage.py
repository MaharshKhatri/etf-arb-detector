import os
import json
import pandas as pd
from pathlib import Path


class DataStorage:
    """
    Handles reading raw .parquet files and saving processed spread data.

    Directory conventions
    ---------------------
    data/raw/        – one .parquet file per ticker, named <TICKER>.parquet
    data/processed/  – one .parquet file per pair, named <pair_name>.parquet

    Each raw file is expected to have at least:
        - a DatetimeIndex  *or*  a column named 'timestamp' / 'date' / 'datetime'
        - a column named 'close' or 'price' (case-insensitive) that is used as
          the price series; the first numeric column is used as a fallback.

    Pair metadata (hedge ratio, ticker symbols) is resolved from an optional
    JSON registry at  data/raw/<pair_name>.json  with the shape:
        {
            "ticker_a": "AAPL",
            "ticker_b": "MSFT",
            "hedge_ratio": 1.23
        }
    If the registry file is absent the caller can supply the tickers and hedge
    ratio directly via the keyword arguments on `load_spread`.
    """

    RAW_DIR = Path("data/raw")
    PROCESSED_DIR = Path("data/processed")

    # Column name candidates searched in order (case-insensitive)
    _PRICE_COLUMNS = ["close", "price", "adj_close", "adjusted_close", "last"]
    _TIME_COLUMNS = ["timestamp", "date", "datetime", "time", "index"]

    # ------------------------------------------------------------------ #
    #  Construction                                                        #
    # ------------------------------------------------------------------ #

    def __init__(self, raw_dir: str | Path | None = None, processed_dir: str | Path | None = None):
        self.raw_dir = Path(raw_dir) if raw_dir is not None else self.RAW_DIR
        self.processed_dir = Path(processed_dir) if processed_dir is not None else self.PROCESSED_DIR

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def load_spread(
        self,
        pair_name: str,
        *,
        ticker_a: str | None = None,
        ticker_b: str | None = None,
        hedge_ratio: float | None = None,
        fill_method: str = "ffill",
    ) -> pd.Series:
        """
        Load both tickers for *pair_name*, align their timestamps, and return
        the spread  price_A - hedge_ratio * price_B  as a named pd.Series.

        Parameters
        ----------
        pair_name : str
            Logical name for the pair (e.g. ``"AAPL_MSFT"``).  Used to look up
            the optional registry JSON and as the name of the returned Series.
        ticker_a, ticker_b : str, optional
            Override the tickers found in the registry file.
        hedge_ratio : float, optional
            Override the hedge ratio found in the registry file.  Defaults to
            1.0 when neither the registry nor this argument supplies a value.
        fill_method : {'ffill', 'bfill', 'none'}, optional
            How to handle NaNs introduced by timestamp alignment.
            ``'none'`` skips filling (NaNs propagate into the spread).

        Returns
        -------
        pd.Series
            DatetimeIndex spread series named *pair_name*.

        Raises
        ------
        FileNotFoundError
            When a required .parquet file cannot be found.
        ValueError
            When ticker information cannot be resolved.
        """
        meta = self._load_pair_meta(pair_name)

        ticker_a = ticker_a or meta.get("ticker_a")
        ticker_b = ticker_b or meta.get("ticker_b")
        hedge_ratio = hedge_ratio if hedge_ratio is not None else meta.get("hedge_ratio", 1.0)

        if not ticker_a or not ticker_b:
            raise ValueError(
                f"Cannot resolve ticker symbols for pair '{pair_name}'. "
                "Pass ticker_a / ticker_b explicitly or provide a registry JSON."
            )

        series_a = self._load_price_series(ticker_a)
        series_b = self._load_price_series(ticker_b)

        # Align on the union of both indices, then restrict to the intersection
        combined = pd.concat({"A": series_a, "B": series_b}, axis=1)
        combined = combined.dropna(how="all")

        if fill_method == "ffill":
            combined = combined.ffill()
        elif fill_method == "bfill":
            combined = combined.bfill()

        # Drop any rows still containing NaN after filling
        combined = combined.dropna()

        spread = combined["A"] - hedge_ratio * combined["B"]
        spread.name = pair_name
        return spread

    def save_processed_spread(self, pair_name: str, spread_series: pd.Series) -> Path:
        """
        Persist a cleaned spread Series to ``data/processed/<pair_name>.parquet``.

        Parameters
        ----------
        pair_name : str
            Used as the filename stem.
        spread_series : pd.Series
            The spread data to persist.  Its index should be a DatetimeIndex.

        Returns
        -------
        pathlib.Path
            Absolute path of the written file.

        Raises
        ------
        TypeError
            When *spread_series* is not a pd.Series.
        """
        if not isinstance(spread_series, pd.Series):
            raise TypeError(f"Expected pd.Series, got {type(spread_series).__name__}.")

        self.processed_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.processed_dir / f"{pair_name}.parquet"

        df = spread_series.to_frame(name=spread_series.name or "spread")
        df.to_parquet(out_path, index=True, engine="pyarrow", compression="snappy")
        return out_path.resolve()

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _load_pair_meta(self, pair_name: str) -> dict:
        """Return metadata from the registry JSON if it exists, else {}."""
        registry_path = self.raw_dir / f"{pair_name}.json"
        if registry_path.exists():
            with registry_path.open() as fh:
                return json.load(fh)
        return {}

    def _load_price_series(self, ticker: str) -> pd.Series:
        """
        Load the price column from ``data/raw/<ticker>.parquet`` and return it
        as a pd.Series with a DatetimeIndex.
        """
        path = self.raw_dir / f"{ticker}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"Raw data file not found for ticker '{ticker}': {path}"
            )

        df: pd.DataFrame = pd.read_parquet(path, engine="pyarrow")
        df = self._ensure_datetime_index(df, ticker)
        price_col = self._resolve_price_column(df, ticker)
        series = df[price_col].copy()
        series.index.name = "timestamp"
        return series

    def _ensure_datetime_index(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Convert the DataFrame to have a sorted DatetimeIndex."""
        if isinstance(df.index, pd.DatetimeIndex):
            return df.sort_index()

        # Try to promote a time-like column to the index
        lower_cols = {c.lower(): c for c in df.columns}
        for candidate in self._TIME_COLUMNS:
            if candidate in lower_cols:
                col = lower_cols[candidate]
                df = df.set_index(col)
                df.index = pd.to_datetime(df.index)
                df.index.name = "timestamp"
                return df.sort_index()

        # Last resort: try to coerce the existing index
        try:
            df.index = pd.to_datetime(df.index)
            df.index.name = "timestamp"
            return df.sort_index()
        except Exception as exc:
            raise ValueError(
                f"Cannot determine a datetime index for ticker '{ticker}'. "
                "Ensure the file has a DatetimeIndex or a recognisable time column."
            ) from exc

    def _resolve_price_column(self, df: pd.DataFrame, ticker: str) -> str:
        """Return the name of the price column to use."""
        lower_map = {c.lower(): c for c in df.columns}

        for candidate in self._PRICE_COLUMNS:
            if candidate in lower_map:
                return lower_map[candidate]

        # Fallback: first numeric column
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if numeric_cols:
            return numeric_cols[0]

        raise ValueError(
            f"No usable price column found for ticker '{ticker}'. "
            f"Available columns: {list(df.columns)}"
        )
