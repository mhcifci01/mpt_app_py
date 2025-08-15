import pandas as pd
from pathlib import Path
from typing import List, Optional
import yfinance as yf

def load_prices(tickers: List[str], start: str, end: Optional[str] = None, cache_dir: str = ".cache") -> pd.DataFrame:
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    key = f"{'-'.join(tickers)}_{start}_{end or 'latest'}".replace(' ', '').replace(',', '_')
    cache_fp = Path(cache_dir) / f"{key}.parquet"
    if cache_fp.exists():
        return pd.read_parquet(cache_fp)

    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        data = data['Close']
    data = data.dropna(how="all").ffill().dropna()
    data.to_parquet(cache_fp)
    return data

def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()
