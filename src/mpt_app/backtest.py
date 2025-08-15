import numpy as np
import pandas as pd
from .optimizer import annualize, max_sharpe, global_min_var

def rebalance_monthly(returns: pd.DataFrame, strategy: str = "max_sharpe", rf: float = 0.0, trading_days: int = 252):
    # Resample to month-end windows for estimation; hold weights for the next month
    monthly = returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
    weights = []
    equity = [1.0]

    for i in range(12, len(monthly)):  # warm-up 12 months
        window = monthly.iloc[i-12:i]
        stats = annualize(window, trading_days)

        if strategy == "max_sharpe":
            w, _ = max_sharpe(stats.mu, stats.Sigma, rf)
        elif strategy == "gmv":
            w, _ = global_min_var(stats.mu, stats.Sigma)
        else:
            raise ValueError("strategy must be 'max_sharpe' or 'gmv'")

        weights.append(w)

        # apply weights to next month's daily returns
        next_month = returns[(returns.index > monthly.index[i-1]) & (returns.index <= monthly.index[i])]
        if not next_month.empty:
            port = (next_month @ w).to_numpy()
            equity.append(equity[-1] * np.prod(1 + port))

    dates = monthly.index[12:len(weights)+12]
    return pd.Series(equity[1:], index=dates, name="equity"), pd.DataFrame(weights, index=dates, columns=returns.columns)
