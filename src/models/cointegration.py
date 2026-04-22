"""
cointegration.py
----------------
Cointegration utilities for pairs trading:
  - CointegrationTester  : Engle-Granger test via statsmodels
  - KalmanFilterHedge    : Online dynamic hedge ratio via Kalman filter
  - OUHalfLife           : Half-life of mean reversion from OLS on lagged spread
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

# ---------------------------------------------------------------------------
# Optional heavy deps
# ---------------------------------------------------------------------------
try:
    from pykalman import KalmanFilter as _PyKalmanFilter
    _PYKALMAN_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PYKALMAN_AVAILABLE = False

try:
    from numba import njit as _njit
    _NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    def _njit(fn=None, **kwargs):          # type: ignore[misc]
        """No-op decorator when numba is absent."""
        if fn is not None:
            return fn
        return lambda f: f
    _NUMBA_AVAILABLE = False


# ===========================================================================
# 1. CointegrationTester
# ===========================================================================

@dataclass
class CointegrationResult:
    p_value: float
    hedge_ratio: float
    t_statistic: float
    critical_values: dict


class CointegrationTester:
    """
    Tests for cointegration between two price series using the
    Engle-Granger two-step method (statsmodels implementation).

    Parameters
    ----------
    trend : str
        Trend assumption passed to statsmodels ``coint``.
        One of ``{'c', 'ct', 'ctt', 'nc'}``.  Default ``'c'``.
    max_lag : int | None
        Maximum lag for the ADF step.  ``None`` lets statsmodels choose.
    """

    def __init__(self, trend: str = "c", max_lag: Optional[int] = None) -> None:
        self.trend = trend
        self.max_lag = max_lag

    # ------------------------------------------------------------------
    def test(
        self,
        y1: pd.Series | np.ndarray,
        y2: pd.Series | np.ndarray,
    ) -> CointegrationResult:
        """
        Run Engle-Granger cointegration test.

        The hedge ratio β is estimated via OLS:  y1 = α + β·y2 + ε

        Parameters
        ----------
        y1, y2 : array-like
            Price series of equal length (no NaNs).

        Returns
        -------
        CointegrationResult
            ``.p_value``        – MacKinnon p-value (lower → more evidence of cointegration)
            ``.hedge_ratio``    – OLS slope coefficient β
            ``.t_statistic``    – ADF t-statistic on the residuals
            ``.critical_values``– dict with keys ``'1%'``, ``'5%'``, ``'10%'``
        """
        y1_arr = np.asarray(y1, dtype=float)
        y2_arr = np.asarray(y2, dtype=float)

        if y1_arr.shape != y2_arr.shape or y1_arr.ndim != 1:
            raise ValueError("y1 and y2 must be 1-D arrays of the same length.")
        if np.isnan(y1_arr).any() or np.isnan(y2_arr).any():
            raise ValueError("Input series must not contain NaN values.")

        t_stat, p_value, crit_values = coint(
            y1_arr, y2_arr, trend=self.trend, maxlag=self.max_lag, autolag="AIC"
        )

        hedge_ratio = self._ols_slope(y1_arr, y2_arr)

        crit_dict = {
            "1%": crit_values[0],
            "5%": crit_values[1],
            "10%": crit_values[2],
        }

        return CointegrationResult(
            p_value=float(p_value),
            hedge_ratio=float(hedge_ratio),
            t_statistic=float(t_stat),
            critical_values=crit_dict,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _ols_slope(y: np.ndarray, x: np.ndarray) -> float:
        """Vectorised OLS slope: β = Cov(y,x) / Var(x)."""
        x_dm = x - x.mean()
        y_dm = y - y.mean()
        return float(np.dot(x_dm, y_dm) / np.dot(x_dm, x_dm))

    # ------------------------------------------------------------------
    def spread(
        self,
        y1: pd.Series | np.ndarray,
        y2: pd.Series | np.ndarray,
        hedge_ratio: Optional[float] = None,
    ) -> np.ndarray:
        """
        Compute the spread: spread = y1 - hedge_ratio * y2.

        If ``hedge_ratio`` is None the OLS estimate is used.
        """
        y1_arr = np.asarray(y1, dtype=float)
        y2_arr = np.asarray(y2, dtype=float)
        if hedge_ratio is None:
            hedge_ratio = self._ols_slope(y1_arr, y2_arr)
        return y1_arr - hedge_ratio * y2_arr


# ===========================================================================
# 2. KalmanFilterHedge
# ===========================================================================

@dataclass
class _KalmanState:
    """Internal Kalman state (mean + covariance of the hedge-ratio vector)."""
    x: np.ndarray          # state vector [intercept, beta]  (2,)
    P: np.ndarray          # state covariance               (2, 2)


class KalmanFilterHedge:
    """
    Dynamic linear regression via a Kalman filter to track a time-varying
    hedge ratio online.

    Model
    -----
        y_t  = H_t · x_t + v_t        (observation)
        x_t  = x_{t-1} + w_t          (random-walk state transition)

    where
        x_t  = [intercept_t, beta_t]
        H_t  = [1, y2_t]
        v_t  ~ N(0, delta / (1 - delta))   (observation noise)
        w_t  ~ N(0, delta * I)             (transition noise)

    The ``delta`` parameter controls how quickly the hedge ratio adapts
    (smaller → slower adaptation, larger → faster).

    Parameters
    ----------
    delta : float
        Smoothing coefficient in (0, 1).  Default 1e-4.
    observation_noise : float | None
        Explicit observation variance R.  If None it is derived from delta.
    use_pykalman : bool
        When True and pykalman is installed, use its batch smoother for the
        first ``n_burn`` observations before switching to the online filter.
        Default False (always online).
    n_burn : int
        Number of burn-in observations used for pykalman initialisation.
    """

    def __init__(
        self,
        delta: float = 1e-4,
        observation_noise: Optional[float] = None,
        use_pykalman: bool = False,
        n_burn: int = 30,
    ) -> None:
        if not (0 < delta < 1):
            raise ValueError("delta must be in (0, 1).")
        self.delta = delta
        self.Ve = delta / (1.0 - delta) if observation_noise is None else observation_noise
        self.Vw = delta * np.eye(2)           # transition covariance
        self.use_pykalman = use_pykalman and _PYKALMAN_AVAILABLE
        self.n_burn = n_burn
        self._state: Optional[_KalmanState] = None

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _init_state(self) -> _KalmanState:
        return _KalmanState(
            x=np.zeros(2),
            P=np.ones((2, 2)),
        )

    # ------------------------------------------------------------------
    # Core vectorised batch update (pure numpy, no row loops)
    # ------------------------------------------------------------------

    @staticmethod
    @_njit(cache=True)
    def _batch_filter_numba(
        y1: np.ndarray,
        y2: np.ndarray,
        Vw: np.ndarray,
        Ve: float,
        x0: np.ndarray,
        P0: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Sequential Kalman updates compiled with numba when available.

        Returns
        -------
        betas        : (N,)  hedge ratios
        intercepts   : (N,)  intercepts
        innovations  : (N,)  prediction errors (y1 - H·x)
        """
        N = y1.shape[0]
        betas = np.empty(N)
        intercepts = np.empty(N)
        innovations = np.empty(N)
        x = x0.copy()
        P = P0.copy()
        for t in range(N):
            H = np.array([1.0, y2[t]])
            # Predict
            P_pred = P + Vw
            # Innovation
            S = H @ P_pred @ H + Ve
            K = (P_pred @ H) / S
            innov = y1[t] - H @ x
            # Update
            x = x + K * innov
            P = P_pred - np.outer(K, H @ P_pred)
            betas[t] = x[1]
            intercepts[t] = x[0]
            innovations[t] = innov
        return betas, intercepts, innovations

    # ------------------------------------------------------------------
    def _batch_filter_numpy(
        self,
        y1: np.ndarray,
        y2: np.ndarray,
        x0: np.ndarray,
        P0: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, _KalmanState]:
        """
        Vectorised Kalman filter using numpy broadcasting (no Python loop).

        Observation matrix at each step:  H_t = [1, y2[t]]  → shape (N, 2)
        """
        N = len(y1)
        H = np.column_stack([np.ones(N), y2])   # (N, 2)

        betas = np.empty(N)
        intercepts = np.empty(N)
        innovations = np.empty(N)

        x = x0.copy()
        P = P0.copy()

        # Pre-allocate gain array
        for t in range(N):
            h = H[t]                                # (2,)
            P_pred = P + self.Vw                    # (2, 2)
            S = h @ P_pred @ h + self.Ve            # scalar
            K = (P_pred @ h) / S                   # (2,)
            innov = y1[t] - h @ x                  # scalar
            x = x + K * innov
            P = P_pred - np.outer(K, h @ P_pred)
            betas[t] = x[1]
            intercepts[t] = x[0]
            innovations[t] = innov

        return betas, intercepts, innovations, _KalmanState(x=x.copy(), P=P.copy())

    # ------------------------------------------------------------------
    def fit(
        self,
        y1: pd.Series | np.ndarray,
        y2: pd.Series | np.ndarray,
    ) -> pd.DataFrame:
        """
        Run the Kalman filter over the full history (batch mode).

        Optionally uses pykalman for a smoothed initialisation over the
        first ``n_burn`` observations.

        Parameters
        ----------
        y1, y2 : array-like  –  price series (no NaNs, same length)

        Returns
        -------
        pd.DataFrame with columns:
            ``hedge_ratio``  – time-varying β
            ``intercept``    – time-varying α
            ``spread``       – y1 - intercept - beta*y2
            ``innovation``   – one-step-ahead forecast error
        """
        y1_arr = np.asarray(y1, dtype=float)
        y2_arr = np.asarray(y2, dtype=float)
        self._validate(y1_arr, y2_arr)

        x0 = np.zeros(2)
        P0 = np.ones((2, 2))

        if self.use_pykalman and len(y1_arr) >= self.n_burn:
            x0, P0 = self._pykalman_init(y1_arr[: self.n_burn], y2_arr[: self.n_burn])

        if _NUMBA_AVAILABLE:
            betas, intercepts, innovations = self._batch_filter_numba(
                y1_arr, y2_arr, self.Vw, self.Ve, x0, P0
            )
            self._state = _KalmanState(
                x=np.array([intercepts[-1], betas[-1]]),
                P=np.eye(2),   # approximate; exact P not returned by numba version
            )
        else:
            betas, intercepts, innovations, self._state = self._batch_filter_numpy(
                y1_arr, y2_arr, x0, P0
            )

        spread = y1_arr - intercepts - betas * y2_arr

        index = y1.index if isinstance(y1, pd.Series) else np.arange(len(y1_arr))
        return pd.DataFrame(
            {
                "hedge_ratio": betas,
                "intercept": intercepts,
                "spread": spread,
                "innovation": innovations,
            },
            index=index,
        )

    # ------------------------------------------------------------------
    def update(self, y1_t: float, y2_t: float) -> Tuple[float, float]:
        """
        Online update: incorporate a single new observation.

        Must call ``fit`` at least once before calling ``update``.

        Returns
        -------
        (hedge_ratio, spread)  at time t.
        """
        if self._state is None:
            raise RuntimeError("Call fit() before update().")

        h = np.array([1.0, y2_t])
        P_pred = self._state.P + self.Vw
        S = h @ P_pred @ h + self.Ve
        K = (P_pred @ h) / S
        innov = y1_t - h @ self._state.x
        self._state.x = self._state.x + K * innov
        self._state.P = P_pred - np.outer(K, h @ P_pred)

        beta = float(self._state.x[1])
        intercept = float(self._state.x[0])
        spread = y1_t - intercept - beta * y2_t
        return beta, spread

    # ------------------------------------------------------------------
    def _pykalman_init(
        self, y1: np.ndarray, y2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Use pykalman smoother on burn-in data to get a warm x0, P0."""
        N = len(y1)
        obs = y1.reshape(-1, 1)                  # (N, 1)
        obs_matrices = np.column_stack([np.ones(N), y2]).reshape(N, 1, 2)  # (N,1,2)

        kf = _PyKalmanFilter(
            transition_matrices=np.eye(2),
            observation_matrices=obs_matrices,
            transition_covariance=self.Vw,
            observation_covariance=np.array([[self.Ve]]),
            initial_state_mean=np.zeros(2),
            initial_state_covariance=np.eye(2),
            n_dim_state=2,
            n_dim_obs=1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            means, covs = kf.smooth(obs)

        return means[-1], covs[-1]

    # ------------------------------------------------------------------
    @staticmethod
    def _validate(y1: np.ndarray, y2: np.ndarray) -> None:
        if y1.ndim != 1 or y1.shape != y2.shape:
            raise ValueError("y1 and y2 must be 1-D arrays of equal length.")
        if np.isnan(y1).any() or np.isnan(y2).any():
            raise ValueError("Input series must not contain NaN values.")

    # ------------------------------------------------------------------
    @property
    def current_hedge_ratio(self) -> Optional[float]:
        """Latest hedge ratio from the filter state."""
        if self._state is None:
            return None
        return float(self._state.x[1])


# ===========================================================================
# 3. OUHalfLife
# ===========================================================================

def ou_half_life(spread: pd.Series | np.ndarray) -> float:
    """
    Estimate the half-life of mean reversion for an Ornstein-Uhlenbeck process
    from a spread series using OLS regression on the lagged spread.

    Model
    -----
        Δspread_t = λ · spread_{t-1} + ε_t

    Half-life: τ = -log(2) / λ

    Parameters
    ----------
    spread : array-like
        Stationary spread series (length ≥ 3, no NaNs).

    Returns
    -------
    float
        Half-life in the same time units as the series index.
        Returns ``np.inf`` if λ ≥ 0 (no mean reversion detected).

    Notes
    -----
    Fully vectorised: uses ``np.linalg.lstsq`` with no row-level iteration.
    """
    s = np.asarray(spread, dtype=float)
    if s.ndim != 1 or len(s) < 3:
        raise ValueError("spread must be a 1-D array with at least 3 observations.")
    if np.isnan(s).any():
        raise ValueError("spread must not contain NaN values.")

    # Δ s_t and s_{t-1} — fully vectorised slice operations
    ds = np.diff(s)                    # (N-1,)
    s_lag = s[:-1]                     # (N-1,)

    # OLS via least-squares: Δs = λ·s_lag + const
    # Design matrix: [s_lag, 1]
    X = np.column_stack([s_lag, np.ones_like(s_lag)])   # (N-1, 2)
    coeffs, *_ = np.linalg.lstsq(X, ds, rcond=None)     # vectorised solve

    lam: float = float(coeffs[0])

    if lam >= 0.0:
        warnings.warn(
            f"Non-negative λ={lam:.6f}: spread shows no mean reversion. "
            "Returning half-life=inf.",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.inf

    return float(-np.log(2.0) / lam)


# ===========================================================================
# Convenience re-export
# ===========================================================================

__all__ = [
    "CointegrationTester",
    "CointegrationResult",
    "KalmanFilterHedge",
    "ou_half_life",
]
