import click
from .config import AppConfig
from .data import load_prices, to_returns
from .optimizer import annualize, efficient_frontier, global_min_var, max_sharpe, portfolio_perf
from .plot import plot_efficient_frontier

@click.group()
def cli():
    """Modern Portfolio Theory Application (CLI)"""

@cli.command()
@click.option('--tickers', multiple=True, required=True, help='Ticker symbols, e.g. --tickers AAPL MSFT')
@click.option('--start', required=True, help='Start date YYYY-MM-DD')
@click.option('--end', required=False, default=None, help='End date YYYY-MM-DD (optional)')
@click.option('--risk-free', 'rf', default=0.02, type=float, help='Annualized risk-free rate')
def optimize(tickers, start, end, rf):
    cfg = AppConfig(risk_free_rate=rf)
    prices = load_prices(list(tickers), start, end)
    returns = to_returns(prices)
    stats = annualize(returns)

    w_gmv, _ = global_min_var(stats.mu, stats.Sigma)
    w_ms, _ = max_sharpe(stats.mu, stats.Sigma, cfg.risk_free_rate)

    for name, w in [('Global Min Variance', w_gmv), ('Max Sharpe', w_ms)]:
        r, v, s = portfolio_perf(w, stats.mu, stats.Sigma, cfg.risk_free_rate)
        pretty_weights = {sym: round(float(val), 4) for sym, val in zip(returns.columns, w)}
        click.echo(f"{name}: Return={r:.2%} Vol={v:.2%} Sharpe={s:.3f} Weights={pretty_weights}")

@cli.command()
@click.option('--tickers', multiple=True, required=True, help='Ticker symbols')
@click.option('--start', required=True)
@click.option('--end', default=None)
@click.option('--risk-free', 'rf', default=0.02, type=float)
@click.option('--points', default=50, type=int, help='Number of points on the frontier')
def plot(tickers, start, end, rf, points):
    prices = load_prices(list(tickers), start, end)
    returns = to_returns(prices)
    stats = annualize(returns)
    W, R, V = efficient_frontier(stats.mu, stats.Sigma, n_points=points, rf=rf)
    plot_efficient_frontier(R, V, show=True)

if __name__ == '__main__':
    cli()
