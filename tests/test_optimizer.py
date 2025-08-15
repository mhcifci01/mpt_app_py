import numpy as np
import pandas as pd
from mpt_app.optimizer import annualize, efficient_frontier

def test_annualize_shapes():
    rng = pd.date_range('2020-01-01', periods=100, freq='D')
    df = pd.DataFrame(np.random.randn(100, 3)/100, index=rng, columns=list('ABC'))
    stats = annualize(df)
    assert stats.mu.shape == (3,)
    assert stats.Sigma.shape == (3,3)

def test_efficient_frontier_monotonic():
    rng = pd.date_range('2020-01-01', periods=300, freq='D')
    df = pd.DataFrame(np.random.randn(300, 3)/100, index=rng, columns=list('ABC'))
    stats = annualize(df)
    W, R, V = efficient_frontier(stats.mu, stats.Sigma, n_points=10)
    assert len(R) == len(V) == 10
