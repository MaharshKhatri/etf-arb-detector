"""
backtest.py
-----------
Pairs-trading backtester with realistic transaction-cost modelling.

Usage
-----
    bt = PairTradeBacktester(spread, z_entry=2.0, z_exit=0.5)
    trade_log = bt.run()
    print(bt.sharpe_ratio())
    print(bt.max_drawdown())
    false_starts = bt.highlight_false_starts()
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
COMMISSION_PER_SHARE: float = 0.01   # $ per share
MIN_SHARES_PER_LEG: int = 100        # minimum lot size per leg
LATENCY_BARS: int = 2                # bars between signal and fill
FIXED_VOLUME: int = 1000             # shares assumed for slippage calc
TRADING_DAYS_PER_YEAR: int = 252


def _slippage(volume: int = FIXED_VOLUME) -> float:
    """Market-impact cost: 0.0001 * sqrt(volume)."""
    return 0.0001 * math.sqrt(volume)


def _commission(shares: int) -> float:
    """Round-trip commission for one leg."""
    return max(shares * COMMISSION_PER_SHARE, float(MIN_SHARES_PER_LEG * COMMISSION_PER_SHARE))


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------
class PairTradeBacktester:
    """
    Simulate a mean-reversion pairs trade on a pre-computed spread series.

    Parameters
    ----------
    spread : pd.Series
        Time-indexed spread between the two legs (e.g. log-price difference).
    z_entry : float
        Absolute z-score level that triggers a new position.
    z_exit : float
        Absolute z-score level (closer to zero) that triggers a close.
    shares : int
        Number of shares traded per leg (default: MIN_SHARES_PER_LEG).
    risk_free_rate : float
        Annualised risk-free rate used in Sharpe calculation (default: 0.0).
    """

    def __init__(
        self,
        spread: pd.Series,
        z_entry: float = 2.0,
        z_exit: float = 0.5,
        shares: int = MIN_SHARES_PER_LEG,
        risk_free_rate: float = 0.0,
    ) -> None:
        if not isinstance(spread, pd.Series):
            raise TypeError("spread must be a pandas Series.")
        if len(spread) < LATENCY_BARS + 2:
            raise ValueError("spread series is too short to simulate latency.")
        if z_exit >= z_entry:
            raise ValueError("z_exit must be strictly less than z_entry.")

        self.spread: pd.Series = spread.copy()
        self.z_entry: float = float(z_entry)
        self.z_exit: float = float(z_exit)
        self.shares: int = int(shares)
        self.risk_free_rate: float = float(risk_free_rate)

        # Computed lazily
        self._zscore: Optional[pd.Series] = None
        self._trade_log: Optional[pd.DataFrame] = None
        self._equity_curve: Optional[pd.Series] = None

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    @property
    def zscore(self) -> pd.Series:
        """Rolling z-score of the spread (expanding mean/std)."""
        if self._zscore is None:
            mu = self.spread.expanding(min_periods=20).mean()
            sigma = self.spread.expanding(min_periods=20).std()
            self._zscore = (self.spread - mu) / sigma.replace(0, np.nan)
        return self._zscore

    # ------------------------------------------------------------------
    # Core simulation
    # ------------------------------------------------------------------

    def run(self) -> pd.DataFrame:
        """
        Execute the backtest and return the TradeLog DataFrame.

        Returns
        -------
        pd.DataFrame
            Columns: entry_time, exit_time, pnl_gross, pnl_net, exit_reason
        """
        spread = self.spread
        zs = self.zscore
        idx = spread.index
        n = len(idx)

        cost_per_trade = _commission(self.shares) + _slippage(FIXED_VOLUME) * self.shares

        records = []
        in_trade = False
        direction = 0          # +1 short spread, -1 long spread
        signal_bar = -1
        entry_bar = -1
        entry_price = np.nan

        i = 0
        while i < n:
            z = zs.iloc[i]

            if not in_trade:
                # Check for entry signal
                if not np.isnan(z) and abs(z) >= self.z_entry:
                    direction = -1 if z > 0 else +1   # fade the extreme
                    signal_bar = i
                    fill_bar = min(signal_bar + LATENCY_BARS, n - 1)
                    entry_bar = fill_bar
                    entry_price = spread.iloc[entry_bar]
                    in_trade = True
                    i = entry_bar + 1
                    continue
            else:
                # Check exit conditions
                exit_reason: Optional[str] = None

                # Mean reversion achieved
                if direction == -1 and z <= self.z_exit:
                    exit_reason = "mean_reversion"
                elif direction == +1 and z >= -self.z_exit:
                    exit_reason = "mean_reversion"

                # Stop-loss: z moved further against us past 2× entry threshold
                stop_level = 2.0 * self.z_entry
                if direction == -1 and z <= -stop_level:
                    exit_reason = "stop_loss"
                elif direction == +1 and z >= stop_level:
                    exit_reason = "stop_loss"

                # End of series
                if i == n - 1 and exit_reason is None:
                    exit_reason = "end_of_series"

                if exit_reason is not None:
                    exit_price = spread.iloc[i]
                    pnl_gross = direction * (entry_price - exit_price) * self.shares
                    pnl_net = pnl_gross - 2.0 * cost_per_trade  # entry + exit

                    records.append(
                        {
                            "entry_time": idx[entry_bar],
                            "exit_time": idx[i],
                            "direction": direction,
                            "pnl_gross": round(pnl_gross, 6),
                            "pnl_net": round(pnl_net, 6),
                            "exit_reason": exit_reason,
                        }
                    )
                    in_trade = False
                    direction = 0

            i += 1

        columns = ["entry_time", "exit_time", "direction",
                   "pnl_gross", "pnl_net", "exit_reason"]
        self._trade_log = (
            pd.DataFrame(records, columns=columns)
            if records
            else pd.DataFrame(columns=columns)
        )

        self._build_equity_curve()
        return self._trade_log

    # ------------------------------------------------------------------
    # Equity curve
    # ------------------------------------------------------------------

    def _build_equity_curve(self) -> None:
        """Construct a bar-indexed cumulative P&L series from the trade log."""
        if self._trade_log is None or self._trade_log.empty:
            self._equity_curve = pd.Series(
                0.0, index=self.spread.index, name="equity"
            )
            return

        pnl = pd.Series(0.0, index=self.spread.index, name="equity")
        for _, row in self._trade_log.iterrows():
            if row["exit_time"] in pnl.index:
                pnl.loc[row["exit_time"]] += row["pnl_net"]

        self._equity_curve = pnl.cumsum()

    # ------------------------------------------------------------------
    # Performance metrics
    # ------------------------------------------------------------------

    def sharpe_ratio(self, frequency: str = "daily") -> float:
        """
        Annualised Sharpe Ratio computed from per-bar net P&L.

        Parameters
        ----------
        frequency : str
            Sampling frequency of the spread index.
            Supported: 'daily' (252), 'hourly' (252*6.5), 'minutely' (252*390).

        Returns
        -------
        float
            Annualised Sharpe Ratio.  NaN if insufficient data.
        """
        if self._trade_log is None:
            raise RuntimeError("Call run() before computing metrics.")

        freq_map = {
            "daily": TRADING_DAYS_PER_YEAR,
            "hourly": TRADING_DAYS_PER_YEAR * 7,
            "minutely": TRADING_DAYS_PER_YEAR * 390,
        }
        ann_factor = freq_map.get(frequency, TRADING_DAYS_PER_YEAR)

        pnl = pd.Series(0.0, index=self.spread.index)
        for _, row in self._trade_log.iterrows():
            if row["exit_time"] in pnl.index:
                pnl.loc[row["exit_time"]] += row["pnl_net"]

        excess = pnl - (self.risk_free_rate / ann_factor)
        std = excess.std()
        if std == 0 or np.isnan(std):
            return np.nan

        return float((excess.mean() / std) * math.sqrt(ann_factor))

    def max_drawdown(self) -> float:
        """
        Maximum peak-to-trough drawdown of the cumulative equity curve.

        Returns
        -------
        float
            Max drawdown as a positive dollar value.
            0.0 if no trades were executed.
        """
        if self._equity_curve is None or self._equity_curve.empty:
            return 0.0

        eq = self._equity_curve
        rolling_peak = eq.cummax()
        drawdowns = rolling_peak - eq
        return float(drawdowns.max())

    # ------------------------------------------------------------------
    # False-Start detection
    # ------------------------------------------------------------------

    def highlight_false_starts(self, reversal_bars: int = 3) -> pd.DataFrame:
        """
        Identify "False Start" trades: positions that initially moved in the
        expected direction but reversed within ``reversal_bars`` bars, causing
        a loss.

        A trade is classified as a False Start if:
          1. The gross P&L is negative (losing trade).
          2. The spread initially moved favourably (i.e. z-score began
             reverting toward zero) for at least one bar before turning.

        Parameters
        ----------
        reversal_bars : int
            Number of bars after entry to check for an initial favourable move.

        Returns
        -------
        pd.DataFrame
            Subset of the trade log annotated with a ``false_start`` column.
        """
        if self._trade_log is None:
            raise RuntimeError("Call run() before highlighting false starts.")
        if self._trade_log.empty:
            return self._trade_log.assign(false_start=pd.Series(dtype=bool))

        zs = self.zscore
        idx = self.spread.index

        false_start_flags = []
        for _, row in self._trade_log.iterrows():
            is_false_start = False
            if row["pnl_gross"] < 0:
                try:
                    entry_pos = idx.get_loc(row["entry_time"])
                    check_end = min(entry_pos + reversal_bars, len(idx) - 1)
                    post_entry_z = zs.iloc[entry_pos : check_end + 1]
                    direction = row["direction"]

                    # Favourable: z-score initially moving toward zero
                    if direction == -1:
                        # We are short spread; z was positive; favourable = z decreasing
                        favourable_move = any(
                            post_entry_z.iloc[k] < post_entry_z.iloc[k - 1]
                            for k in range(1, len(post_entry_z))
                        )
                    else:
                        # We are long spread; z was negative; favourable = z increasing
                        favourable_move = any(
                            post_entry_z.iloc[k] > post_entry_z.iloc[k - 1]
                            for k in range(1, len(post_entry_z))
                        )

                    is_false_start = favourable_move
                except (KeyError, IndexError):
                    pass

            false_start_flags.append(is_false_start)

        result = self._trade_log.copy()
        result["false_start"] = false_start_flags
        return result

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def trade_log(self) -> pd.DataFrame:
        """Return the trade log (run() must be called first)."""
        if self._trade_log is None:
            raise RuntimeError("Call run() first.")
        return self._trade_log

    @property
    def equity_curve(self) -> pd.Series:
        """Return the cumulative net equity curve."""
        if self._equity_curve is None:
            raise RuntimeError("Call run() first.")
        return self._equity_curve

    def summary(self) -> dict:
        """Return a concise performance summary dict."""
        if self._trade_log is None:
            raise RuntimeError("Call run() first.")
        tl = self._trade_log
        n_trades = len(tl)
        winners = (tl["pnl_net"] > 0).sum()
        return {
            "n_trades": n_trades,
            "win_rate": round(winners / n_trades, 4) if n_trades else np.nan,
            "total_pnl_net": round(tl["pnl_net"].sum(), 4),
            "avg_pnl_net": round(tl["pnl_net"].mean(), 4) if n_trades else np.nan,
            "sharpe_ratio": round(self.sharpe_ratio(), 4),
            "max_drawdown": round(self.max_drawdown(), 4),
        }
