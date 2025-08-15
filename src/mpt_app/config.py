from dataclasses import dataclass

@dataclass
class AppConfig:
    risk_free_rate: float = 0.02  # annualized
    trading_days: int = 252
