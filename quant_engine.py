import numpy as np
import pandas as pd
import yfinance as yf
from typing import Dict, Any, List

class QuantitativeEngine:
    """High-performance vectorized backtesting engine with risk-adjusted position sizing and advanced metrics."""
    
    def __init__(self, ticker: str, start: str, end: str, interval: str = "1d", initial_capital: float = 100000.0):
        self.ticker = ticker
        self.start = start
        self.end = end
        self.interval = interval
        self.initial_capital = initial_capital

    def fetch_and_clean_data(self) -> pd.DataFrame:
        """Ingests historical market matrices and cleans structural parsing drops."""
        df = yf.download(self.ticker, start=self.start, end=self.end, interval=self.interval, auto_adjust=True)
        if df.empty:
            raise ValueError(f"No market data returned for asset scope: {self.ticker}")
        
        # Flatten multi-level columns if any (e.g. ('Close', 'AAPL') -> 'Close')
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
        df = df.dropna()
        return df

    @staticmethod
    def standardize_external_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Standardizes columns of custom/Kaggle dataframes to match quant engine expectations."""
        df = df.copy()
        
        # Case-insensitive header matching
        col_mapping = {}
        for col in df.columns:
            col_lower = str(col).lower().strip()
            if 'date' in col_lower or 'time' in col_lower or 'timestamp' in col_lower:
                col_mapping[col] = 'Date'
            elif 'open' in col_lower:
                col_mapping[col] = 'Open'
            elif 'high' in col_lower:
                col_mapping[col] = 'High'
            elif 'low' in col_lower:
                col_mapping[col] = 'Low'
            elif 'close' in col_lower or 'price' in col_lower:
                col_mapping[col] = 'Close'
            elif 'vol' in col_lower:
                col_mapping[col] = 'Volume'
                
        df = df.rename(columns=col_mapping)
        
        # Setup index as DatetimeIndex
        if 'Date' in df.columns:
            # Convert Date column to index
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.set_index('Date')
        elif not isinstance(df.index, pd.DatetimeIndex):
            try:
                df.index = pd.to_datetime(df.index)
            except Exception:
                # Fallback: create mock daily dates from today going backwards
                df.index = pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq='D')
                
        df.index.name = 'Date'
        df = df.sort_index()
        
        # Verify necessary price column
        if 'Close' not in df.columns:
            raise ValueError("External dataset must contain a 'Close' or 'Price' column.")
            
        # Filter for essential numeric series
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        cols_to_keep = [col for col in required_cols if col in df.columns]
        
        df = df[cols_to_keep].dropna()
        # Ensure floating data types
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna()
        return df

    def execute_mean_reversion_strategy(self, lookback: int = 20, entry_z: float = 2.0, exit_z: float = 0.5, 
                                       position_sizing: str = "constant", target_volatility: float = 0.15,
                                       commission_rate: float = 0.0005, slippage_rate: float = 0.0002,
                                       external_df: pd.DataFrame = None) -> pd.DataFrame:
        """Vectorized execution framework tracking price displacement and volatility target sizing."""
        
        # Load custom data if provided, else download from Yahoo Finance
        if external_df is not None:
            df = self.standardize_external_dataframe(external_df)
            # Filter dates
            start_pd = pd.to_datetime(self.start)
            end_pd = pd.to_datetime(self.end)
            df = df[(df.index >= start_pd) & (df.index <= end_pd)]
            if df.empty:
                raise ValueError(f"No records found in custom dataset between {self.start} and {self.end}.")
        else:
            df = self.fetch_and_clean_data()
        
        # Calculate log daily returns
        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # Rolling statistical windows (Moving Average and Standard Deviation)
        df['Rolling_Mean'] = df['Close'].rolling(window=lookback).mean()
        df['Rolling_Std'] = df['Close'].rolling(window=lookback).std()
        
        # Compute dynamic Z-Score
        df['Z_Score'] = (df['Close'] - df['Rolling_Mean']) / df['Rolling_Std']
        
        # Generate Signals
        df['Signal'] = np.where(df['Z_Score'] < -entry_z, 1, np.nan)
        df['Signal'] = np.where(df['Z_Score'] > entry_z, -1, df['Signal'])
        df['Signal'] = np.where(np.abs(df['Z_Score']) < exit_z, 0, df['Signal'])
        
        # Base signal forward fill
        base_position = df['Signal'].ffill().fillna(0)
        
        # Determine annualization factor for volatility sizing
        if len(df) > 1:
            time_diff = df.index[-1] - df.index[0]
            years = time_diff.days / 365.25
            annual_factor = len(df) / years if years > 0 else 252.0
        else:
            annual_factor = 252.0
            
        # Position sizing logic
        if position_sizing == "volatility":
            # Calculate rolling volatility of asset returns
            rolling_vol = df['Log_Returns'].rolling(window=lookback).std() * np.sqrt(annual_factor)
            # Position scale is target_vol / rolling_vol
            df['Position_Scale'] = (target_volatility / rolling_vol).clip(upper=2.0) # max leverage of 2.0x
            df['Position_Scale'] = df['Position_Scale'].fillna(1.0) # Fallback to 1.0 if volatility is NaN
            df['Position'] = base_position * df['Position_Scale']
        else:
            df['Position'] = base_position
            
        # Shifted position ensures no lookahead bias
        df['Strategy_Returns_Raw'] = df['Position'].shift(1) * df['Log_Returns']
        
        # Calculate Transaction Costs (Commissions + Slippage) when position changes
        df['Position_Change'] = df['Position'].diff().abs()
        df['Position_Change'] = df['Position_Change'].fillna(df['Position'].abs()) # Initial trade cost
        df['Transaction_Cost'] = df['Position_Change'] * (commission_rate + slippage_rate)
        
        # Adjust strategy returns
        df['Strategy_Returns'] = df['Strategy_Returns_Raw'] - df['Transaction_Cost']
        
        return df

    def calculate_performance_metrics(self, df: pd.DataFrame, commission_rate: float, slippage_rate: float) -> Dict[str, Any]:
        """Calculates advanced risk metrics (Sharpe, Sortino, Calmar, VaR, drawdown duration)."""
        # Calculate equity curves
        df['Cumulative_Market'] = np.exp(df['Log_Returns'].fillna(0).cumsum()) * self.initial_capital
        df['Cumulative_Strategy'] = np.exp(df['Strategy_Returns'].fillna(0).cumsum()) * self.initial_capital
        
        # Dynamic annualization factor
        if len(df) > 1:
            time_diff = df.index[-1] - df.index[0]
            years = time_diff.days / 365.25
            annual_factor = len(df) / years if years > 0 else 252.0
        else:
            annual_factor = 252.0
            
        # Return metrics
        mean_ret = df['Strategy_Returns'].mean()
        std_ret = df['Strategy_Returns'].std()
        
        # Sharpe Ratio (annualized)
        sharpe_ratio = (mean_ret / std_ret) * np.sqrt(annual_factor) if std_ret != 0 and not np.isnan(std_ret) else 0.0
        
        # Sortino Ratio (annualized, penalizing downside volatility)
        downside_returns = df['Strategy_Returns'].copy()
        downside_returns[downside_returns > 0] = 0.0
        downside_std = downside_returns.std()
        sortino_ratio = (mean_ret / downside_std) * np.sqrt(annual_factor) if downside_std != 0 and not np.isnan(downside_std) else 0.0
        
        # Volatility
        volatility = std_ret * np.sqrt(annual_factor) * 100 if std_ret != 0 and not np.isnan(std_ret) else 0.0
        
        # Maximum Drawdown
        cumulative_strategy = df['Cumulative_Strategy']
        running_max = cumulative_strategy.cummax()
        drawdowns = (cumulative_strategy - running_max) / running_max
        max_drawdown = drawdowns.min()
        
        # Calmar Ratio (annualized return / max drawdown)
        strat_ann_ret = mean_ret * annual_factor
        calmar_ratio = (strat_ann_ret / abs(max_drawdown)) if max_drawdown != 0 else 0.0
        
        # Max Drawdown Duration (in Calendar Days)
        current_peak_val = -1.0
        current_peak_date = None
        max_dd_duration_days = 0
        
        for dt, val in cumulative_strategy.items():
            if val >= current_peak_val:
                if current_peak_date is not None:
                    duration = (dt - current_peak_date).days
                    if duration > max_dd_duration_days:
                        max_dd_duration_days = duration
                current_peak_val = val
                current_peak_date = dt
        # Check final open drawdown
        if current_peak_date is not None:
            duration = (cumulative_strategy.index[-1] - current_peak_date).days
            if duration > max_dd_duration_days:
                max_dd_duration_days = duration
                
        # Historical Value at Risk (VaR 95% - daily return confidence boundary)
        var_95 = np.percentile(df['Strategy_Returns'].fillna(0), 5) * 100
        
        # Alpha and Beta against the Buy & Hold Benchmark
        bench_returns = df['Log_Returns'].fillna(0)
        strat_returns = df['Strategy_Returns'].fillna(0)
        cov_matrix = np.cov(strat_returns, bench_returns)
        if not np.isnan(cov_matrix).any() and cov_matrix[1, 1] > 0:
            beta = cov_matrix[0, 1] / cov_matrix[1, 1]
        else:
            beta = 1.0
        alpha = (strat_returns.mean() - beta * bench_returns.mean()) * annual_factor * 100
        
        # Extract trade log
        trades = self.extract_trade_logs(df, commission_rate, slippage_rate)
        trades_df = pd.DataFrame(trades)
        
        win_rate = 0.0
        profit_factor = 0.0
        total_trades = len(trades)
        
        if total_trades > 0:
            winning_trades = trades_df[trades_df['net_profit'] > 0]
            losing_trades = trades_df[trades_df['net_profit'] < 0]
            win_rate = (len(winning_trades) / total_trades) * 100
            gross_profits = winning_trades['net_profit'].sum()
            gross_losses = abs(losing_trades['net_profit'].sum())
            profit_factor = gross_profits / gross_losses if gross_losses > 0 else float('inf')
            
        return {
            "Final_Value": cumulative_strategy.iloc[-1],
            "Total_Return_Pct": ((cumulative_strategy.iloc[-1] / self.initial_capital) - 1) * 100,
            "Market_Return_Pct": ((df['Cumulative_Market'].iloc[-1] / self.initial_capital) - 1) * 100,
            "Sharpe_Ratio": sharpe_ratio,
            "Sortino_Ratio": sortino_ratio,
            "Calmar_Ratio": calmar_ratio,
            "Volatility_Pct": volatility,
            "Max_Drawdown_Pct": max_drawdown * 100,
            "Max_Drawdown_Duration_Days": max_dd_duration_days,
            "VaR_95_Pct": var_95,
            "Alpha_Pct": alpha,
            "Beta": beta,
            "Total_Trades": total_trades,
            "Win_Rate_Pct": win_rate,
            "Profit_Factor": profit_factor,
            "Trades_Log": trades
        }

    def extract_trade_logs(self, df: pd.DataFrame, commission_rate: float, slippage_rate: float) -> List[Dict[str, Any]]:
        """Extracts individual trade details from the position vector for auditing."""
        trades = []
        current_trade = None
        
        for i in range(1, len(df)):
            prev_pos = df['Position'].iloc[i-1]
            curr_pos = df['Position'].iloc[i]
            
            # Position sign transition
            prev_sign = np.sign(prev_pos)
            curr_sign = np.sign(curr_pos)
            
            if prev_sign != curr_sign:
                dt = df.index[i]
                price = df['Close'].iloc[i]
                
                # If there was an open position, we close it
                if prev_sign != 0:
                    if current_trade:
                        current_trade['exit_date'] = dt.strftime('%Y-%m-%d %H:%M:%S') if hasattr(dt, 'strftime') else str(dt)
                        current_trade['exit_price'] = float(price)
                        
                        # Return calculation
                        if current_trade['direction'] == 'LONG':
                            current_trade['return'] = (price / current_trade['entry_price'] - 1)
                        else:
                            current_trade['return'] = (current_trade['entry_price'] / price - 1)
                        
                        cost = (commission_rate + slippage_rate)
                        current_trade['return'] -= cost
                        # Net profit scaled by position size magnitude
                        current_trade['net_profit'] = current_trade['return'] * current_trade['entry_value'] * abs(prev_pos)
                        trades.append(current_trade)
                        current_trade = None
                
                # Open a new position
                if curr_sign != 0:
                    direction = 'LONG' if curr_sign > 0 else 'SHORT'
                    current_trade = {
                        'trade_id': len(trades) + 1,
                        'direction': direction,
                        'entry_date': dt.strftime('%Y-%m-%d %H:%M:%S') if hasattr(dt, 'strftime') else str(dt),
                        'entry_price': float(price),
                        'entry_value': self.initial_capital,
                        'exit_date': None,
                        'exit_price': None,
                        'return': 0.0,
                        'net_profit': 0.0,
                        'cost': (commission_rate + slippage_rate)
                    }
        
        # Close open trade at terminal boundary
        if current_trade:
            dt_end = df.index[-1]
            current_trade['exit_date'] = dt_end.strftime('%Y-%m-%d %H:%M:%S') if hasattr(dt_end, 'strftime') else str(dt_end)
            current_trade['exit_price'] = float(df['Close'].iloc[-1])
            if current_trade['direction'] == 'LONG':
                current_trade['return'] = (df['Close'].iloc[-1] / current_trade['entry_price'] - 1)
            else:
                current_trade['return'] = (current_trade['entry_price'] / df['Close'].iloc[-1] - 1)
            cost = (commission_rate + slippage_rate)
            current_trade['return'] -= cost
            current_trade['net_profit'] = current_trade['return'] * current_trade['entry_value'] * abs(df['Position'].iloc[-1])
            trades.append(current_trade)
            
        return trades
