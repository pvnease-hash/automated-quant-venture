#!/usr/bin/env python3
"""
Automated Multi-Strategy Quant Trading System
Goal-oriented framework for high-return systematic trading.
Includes momentum, mean-reversion, and trend filters with risk management.
Designed for automation and continuous monitoring.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class QuantStrategy:
    def __init__(self, symbols=None, capital=100000, risk_per_trade=0.01, max_positions=5):
        self.symbols = symbols or ["BTC-USD", "ETH-USD", "SOL-USD", "SPY", "QQQ", "GLD"]
        self.capital = capital
        self.risk_per_trade = risk_per_trade
        self.max_positions = max_positions
        self.positions = {}
        self.equity_curve = []
        
    def fetch_data(self, period="3y", interval="1d"):
        data = {}
        for sym in self.symbols:
            try:
                df = yf.download(sym, period=period, interval=interval, progress=False)
                if not df.empty:
                    data[sym] = df['Close'].squeeze()
            except Exception as e:
                print(f"Failed to fetch {sym}: {e}")
        return pd.DataFrame(data).dropna()
    
    def momentum_signal(self, prices, lookback=20):
        returns = prices.pct_change(lookback)
        return returns.rank(axis=1, pct=True)
    
    def mean_reversion_signal(self, prices, window=20, z_thresh=2.0):
        ma = prices.rolling(window).mean()
        std = prices.rolling(window).std()
        zscore = (prices - ma) / std
        signal = pd.DataFrame(0, index=prices.index, columns=prices.columns)
        signal[zscore < -z_thresh] = 1  # Buy oversold
        signal[zscore > z_thresh] = -1  # Sell overbought
        return signal
    
    def trend_filter(self, prices, fast=50, slow=200):
        sma_fast = prices.rolling(fast).mean()
        sma_slow = prices.rolling(slow).mean()
        return (sma_fast > sma_slow).astype(int)
    
    def generate_signals(self, prices):
        mom = self.momentum_signal(prices)
        mr = self.mean_reversion_signal(prices)
        trend = self.trend_filter(prices)
        
        # Composite: momentum top 30% + mean reversion + trend confirmation
        composite = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        composite += (mom > 0.7).astype(float) * 0.4
        composite += (mr == 1).astype(float) * 0.4
        composite += trend * 0.2
        composite = composite.clip(0, 1)
        return composite
    
    def position_size(self, price, volatility, capital_alloc):
        if volatility <= 0:
            return 0
        risk_amount = capital_alloc * self.risk_per_trade
        stop_distance = price * volatility * 2  # 2-sigma stop approx
        shares = risk_amount / stop_distance if stop_distance > 0 else 0
        return max(0, shares)
    
    def backtest(self, prices, rebalance_freq=5):
        signals = self.generate_signals(prices)
        returns = prices.pct_change()
        portfolio_returns = []
        equity = self.capital
        equity_history = [equity]
        
        for i in range(200, len(prices), rebalance_freq):
            if i >= len(prices):
                break
            current_signals = signals.iloc[i]
            top_assets = current_signals.nlargest(self.max_positions)
            top_assets = top_assets[top_assets > 0.3]
            
            if len(top_assets) == 0:
                portfolio_returns.append(0)
                continue
                
            weights = top_assets / top_assets.sum()
            period_return = 0
            for asset, weight in weights.items():
                if asset in returns.columns and i+rebalance_freq < len(returns):
                    asset_ret = returns[asset].iloc[i:i+rebalance_freq].sum()
                    period_return += weight * asset_ret
            
            equity *= (1 + period_return)
            equity_history.append(equity)
            portfolio_returns.append(period_return)
        
        equity_series = pd.Series(equity_history)
        total_return = (equity_series.iloc[-1] / equity_series.iloc[0] - 1) * 100
        max_dd = ((equity_series / equity_series.cummax()) - 1).min() * 100
        sharpe = np.mean(portfolio_returns) / np.std(portfolio_returns) * np.sqrt(252/rebalance_freq) if np.std(portfolio_returns) > 0 else 0
        
        return {
            'total_return_pct': round(total_return, 2),
            'max_drawdown_pct': round(max_dd, 2),
            'sharpe': round(sharpe, 2),
            'final_equity': round(equity_series.iloc[-1], 2),
            'num_rebalances': len(portfolio_returns)
        }
    
    def get_current_signals(self):
        prices = self.fetch_data(period="1y")
        if prices.empty:
            return {}
        signals = self.generate_signals(prices)
        latest = signals.iloc[-1].sort_values(ascending=False)
        return latest[latest > 0.3].to_dict()

if __name__ == "__main__":
    strategy = QuantStrategy(capital=100000)
    print("Fetching data and backtesting...")
    prices = strategy.fetch_data()
    results = strategy.backtest(prices)
    print("\n=== BACKTEST RESULTS (3Y) ===")
    for k, v in results.items():
        print(f"{k}: {v}")
    
    print("\n=== CURRENT SIGNALS ===")
    signals = strategy.get_current_signals()
    for asset, score in signals.items():
        print(f"{asset}: {score:.3f}")
