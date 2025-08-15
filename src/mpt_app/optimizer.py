import numpy as np
import pandas as pd
from dataclasses import dataclass
from scipy.optimize import minimize

@dataclass
class Stats:
    mu: np.ndarray          # annualized mean returns
    Sigma: np.ndarray       # annualized covariance matrix
    ann_factor: float

def annualize(returns: pd.DataFrame, trading_days: int = 252) -> Stats:
    mu = returns.mean().values * trading_days
    Sigma = returns.cov().values * trading_days
    return Stats(mu=mu, Sigma=Sigma, ann_factor=trading_days)

def portfolio_perf(w: np.ndarray, mu: np.ndarray, Sigma: np.ndarray, rf: float):
    w = np.asarray(w)
    port_return = w @ mu
    port_vol = np.sqrt(w @ Sigma @ w)
    sharpe = (port_return - rf) / (port_vol + 1e-12)
    return port_return, port_vol, sharpe

def _constraints(n):
    return ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)

def _bounds(n):
    return tuple((0.0, 1.0) for _ in range(n))

def global_min_var(mu, Sigma):
    n = len(mu)
    x0 = np.ones(n) / n
    res = minimize(lambda w: w @ Sigma @ w, x0, bounds=_bounds(n), constraints=_constraints(n))
    return res.x, res

def max_sharpe(mu, Sigma, rf):
    n = len(mu)
    x0 = np.ones(n) / n
    def obj(w):
        r, v, s = portfolio_perf(w, mu, Sigma, rf)
        return -s
    res = minimize(obj, x0, bounds=_bounds(n), constraints=_constraints(n))
    return res.x, res

def efficient_frontier(mu, Sigma, n_points=50, rf=0.0):
    # Trace EF by targeting returns between min and max achievable with long-only
    n = len(mu)
    w_gmv, _ = global_min_var(mu, Sigma)
    r_min, v_min, _ = portfolio_perf(w_gmv, mu, Sigma, rf)

    # upper target as max single-asset return
    r_max = np.max(mu)

    targets = np.linspace(r_min, r_max, n_points)
    weights, rets, vols = [], [], []

    for rt in targets:
        x0 = np.ones(n) / n
        cons = (
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, t=rt: w @ mu - t},
        )
        res = minimize(lambda w: w @ Sigma @ w, x0, bounds=_bounds(n), constraints=cons)
        if res.success:
            w = res.x
            r, v, _ = portfolio_perf(w, mu, Sigma, rf)
            weights.append(w); rets.append(r); vols.append(v)

    return np.array(weights), np.array(rets), np.array(vols)
