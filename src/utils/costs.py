"""
costs.py - Trading cost calculation utilities.

Functions:
    commission_cost   - Fixed per-share commission for a trade.
    slippage_cost     - Estimated slippage based on trade size vs. volume.
    borrow_cost       - Daily / annualised borrow cost for a short position.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Commission
# ---------------------------------------------------------------------------

def commission_cost(
    shares: float,
    rate_per_share: float = 0.005,
    min_commission: float = 1.00,
    max_commission: float | None = None,
) -> float:
    """Calculate the commission cost for a trade.

    Args:
        shares:           Number of shares traded (positive).
        rate_per_share:   Commission charged per share (default $0.005).
        min_commission:   Minimum commission per order (default $1.00).
        max_commission:   Optional maximum commission cap per order.

    Returns:
        Commission cost in dollars (≥ 0).

    Raises:
        ValueError: If shares or rate_per_share is negative.

    Examples:
        >>> commission_cost(100)
        1.0
        >>> commission_cost(1000)
        5.0
        >>> commission_cost(1000, max_commission=3.0)
        3.0
    """
    if shares < 0:
        raise ValueError(f"shares must be non-negative, got {shares}")
    if rate_per_share < 0:
        raise ValueError(f"rate_per_share must be non-negative, got {rate_per_share}")

    cost = shares * rate_per_share
    cost = max(cost, min_commission)

    if max_commission is not None:
        if max_commission < 0:
            raise ValueError(f"max_commission must be non-negative, got {max_commission}")
        cost = min(cost, max_commission)

    return cost


# ---------------------------------------------------------------------------
# Slippage
# ---------------------------------------------------------------------------

def slippage_cost(
    shares: float,
    price: float,
    avg_daily_volume: float,
    volatility: float = 0.02,
    impact_coefficient: float = 0.1,
) -> float:
    """Estimate market-impact slippage using a square-root impact model.

    The model follows the well-known square-root law:

        slippage_bps = impact_coefficient * volatility * sqrt(participation_rate)

    where participation_rate = shares / avg_daily_volume.

    Args:
        shares:             Number of shares to trade.
        price:              Current mid price per share.
        avg_daily_volume:   Average daily traded volume in shares.
        volatility:         Daily return volatility as a decimal (default 2 %).
        impact_coefficient: Dimensionless scaling constant (default 0.1).

    Returns:
        Expected slippage cost in dollars (≥ 0).

    Raises:
        ValueError: If any numeric argument is negative, or avg_daily_volume
                    is zero.

    Examples:
        >>> round(slippage_cost(1_000, 50.0, 1_000_000), 4)
        1.5811
        >>> slippage_cost(0, 50.0, 1_000_000)
        0.0
    """
    if shares < 0:
        raise ValueError(f"shares must be non-negative, got {shares}")
    if price <= 0:
        raise ValueError(f"price must be positive, got {price}")
    if avg_daily_volume <= 0:
        raise ValueError(f"avg_daily_volume must be positive, got {avg_daily_volume}")
    if volatility < 0:
        raise ValueError(f"volatility must be non-negative, got {volatility}")
    if impact_coefficient < 0:
        raise ValueError(f"impact_coefficient must be non-negative, got {impact_coefficient}")

    if shares == 0:
        return 0.0

    participation_rate = shares / avg_daily_volume
    slippage_fraction = impact_coefficient * volatility * (participation_rate ** 0.5)
    return slippage_fraction * shares * price


# ---------------------------------------------------------------------------
# Borrow cost (short selling)
# ---------------------------------------------------------------------------

def borrow_cost(
    shares: float,
    price: float,
    annualised_rate: float,
    holding_days: int = 1,
    day_count: int = 360,
) -> float:
    """Calculate the stock-borrow cost for a short position.

    Borrow fees are charged on the *market value* of borrowed shares:

        borrow_cost = market_value * annualised_rate * (holding_days / day_count)

    Args:
        shares:           Number of shares sold short (positive).
        price:            Current price per share used to mark the position.
        annualised_rate:  Annualised borrow rate as a decimal (e.g. 0.03 = 3 %).
        holding_days:     Number of calendar days the position is held (default 1).
        day_count:        Day-count convention denominator (default 360).

    Returns:
        Total borrow cost in dollars (≥ 0).

    Raises:
        ValueError: If any argument violates domain constraints.

    Examples:
        >>> round(borrow_cost(1000, 50.0, 0.03, holding_days=30), 4)
        125.0
        >>> borrow_cost(0, 50.0, 0.03)
        0.0
    """
    if shares < 0:
        raise ValueError(f"shares must be non-negative, got {shares}")
    if price <= 0:
        raise ValueError(f"price must be positive, got {price}")
    if annualised_rate < 0:
        raise ValueError(f"annualised_rate must be non-negative, got {annualised_rate}")
    if holding_days < 0:
        raise ValueError(f"holding_days must be non-negative, got {holding_days}")
    if day_count <= 0:
        raise ValueError(f"day_count must be positive, got {day_count}")

    market_value = shares * price
    return market_value * annualised_rate * (holding_days / day_count)


# ---------------------------------------------------------------------------
# Convenience: total round-trip cost
# ---------------------------------------------------------------------------

def total_trade_cost(
    shares: float,
    price: float,
    avg_daily_volume: float,
    is_short: bool = False,
    holding_days: int = 1,
    annualised_borrow_rate: float = 0.0,
    commission_rate: float = 0.005,
    min_commission: float = 1.00,
    max_commission: float | None = None,
    volatility: float = 0.02,
    impact_coefficient: float = 0.1,
    day_count: int = 360,
) -> dict[str, float]:
    """Aggregate all trading costs into a single summary dict.

    Returns a dictionary with keys:
        ``commission``  - One-way commission.
        ``slippage``    - One-way slippage estimate.
        ``borrow``      - Borrow cost over ``holding_days`` (0 if not short).
        ``total``       - Sum of the above three components.

    Examples:
        >>> r = total_trade_cost(500, 100.0, 500_000, is_short=True,
        ...                      holding_days=5, annualised_borrow_rate=0.05)
        >>> set(r.keys()) == {'commission', 'slippage', 'borrow', 'total'}
        True
    """
    comm = commission_cost(shares, commission_rate, min_commission, max_commission)
    slip = slippage_cost(shares, price, avg_daily_volume, volatility, impact_coefficient)
    borr = (
        borrow_cost(shares, price, annualised_borrow_rate, holding_days, day_count)
        if is_short
        else 0.0
    )
    return {
        "commission": comm,
        "slippage": slip,
        "borrow": borr,
        "total": comm + slip + borr,
    }
