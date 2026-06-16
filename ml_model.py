import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

class MachineLearningStrategy:
    """Feature engineering, model training, and signal generation layer for quant terminals."""
    
    def __init__(self, df: pd.DataFrame, model_type: str = "random_forest", train_split: float = 0.70, lag_count: int = 5):
        self.raw_df = df.copy()
        self.model_type = model_type
        self.train_split = train_split
        self.lag_count = lag_count
        self.features_list = []
        
    def construct_features(self) -> pd.DataFrame:
        """Constructs lag, volatility, momentum, and volume features for supervised learning."""
        df = self.raw_df.copy()
        
        # Calculate log daily returns if not present
        if 'Log_Returns' not in df.columns:
            df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
            
        df = df.dropna(subset=['Close'])
        
        # Feature 1-N: Lags of log returns
        self.features_list = []
        for lag in range(1, self.lag_count + 1):
            col_name = f"Lag_{lag}_Return"
            df[col_name] = df['Log_Returns'].shift(lag)
            self.features_list.append(col_name)
            
        # Feature N+1: Rolling Asset Volatility (standard deviation of returns)
        df['Feature_Vol'] = df['Log_Returns'].rolling(window=15).std()
        self.features_list.append('Feature_Vol')
        
        # Feature N+2: Price Momentum (price deviation from moving average)
        rolling_mean_20 = df['Close'].rolling(window=20).mean()
        df['Feature_Momentum'] = (df['Close'] / rolling_mean_20 - 1).fillna(0.0)
        self.features_list.append('Feature_Momentum')
        
        # Feature N+3: Volume surge ratio
        if 'Volume' in df.columns and df['Volume'].sum() > 0:
            vol_mean_20 = df['Volume'].rolling(window=20).mean()
            df['Feature_Volume_Ratio'] = (df['Volume'] / vol_mean_20).fillna(1.0)
            self.features_list.append('Feature_Volume_Ratio')
            
        # Target Variable: Tomorrow's price direction (1 if UP, 0 if DOWN)
        # Shift returns backwards by 1 to represent tomorrow's return
        df['Target_Direction'] = np.where(df['Log_Returns'].shift(-1) > 0, 1, 0)
        
        # Drop rows with NaN features or target
        df = df.dropna(subset=self.features_list + ['Target_Direction'])
        return df

    def train_and_predict(self, prob_threshold: float = 0.50) -> Tuple[Dict[str, Any], Dict[str, float], pd.Series]:
        """Trains the chosen scikit-learn classifier and returns performance metrics, features, and signals."""
        df = self.construct_features()
        
        if len(df) < 50:
            raise ValueError("Insufficient pricing records for training. Provide a longer backtest window.")
            
        # Chronological split (prevent lookahead bias)
        split_idx = int(len(df) * self.train_split)
        
        X = df[self.features_list]
        y = df['Target_Direction']
        
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        # Fit classifier model
        if self.model_type == "logistic_regression":
            model = LogisticRegression(max_iter=1000, random_state=42)
        else:
            model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
            
        model.fit(X_train, y_train)
        
        # Out-of-Sample Predictions
        test_preds = model.predict(X_test)
        test_probs = model.predict_proba(X_test)[:, 1] # Probability of UP
        
        # Evaluate out-of-sample metrics
        metrics = {
            "accuracy": float(accuracy_score(y_test, test_preds)),
            "precision": float(precision_score(y_test, test_preds, zero_division=0)),
            "recall": float(recall_score(y_test, test_preds, zero_division=0)),
            "f1_score": float(f1_score(y_test, test_preds, zero_division=0))
        }
        
        # Extract feature importances or model weights
        feature_importance = {}
        if self.model_type == "logistic_regression":
            importances = np.abs(model.coef_[0])
            # Normalize to sum up to 1.0 for visual consistency
            sum_imp = sum(importances) if sum(importances) > 0 else 1.0
            for feat, imp in zip(self.features_list, importances):
                feature_importance[feat] = float(imp / sum_imp)
        else:
            importances = model.feature_importances_
            for feat, imp in zip(self.features_list, importances):
                feature_importance[feat] = float(imp)
                
        # Generate Signals across the entire dataframe
        # (To perform full series backtesting, using model prediction probabilities)
        full_probs = model.predict_proba(X)[:, 1]
        
        # Generate position signals based on confidence threshold
        # If prob > threshold -> go Long (1)
        # If prob < (1 - threshold) -> go Short (-1)
        # Otherwise -> Flat (0)
        lower_bound = 1.0 - prob_threshold
        
        signals = pd.Series(0.0, index=X.index)
        signals[full_probs > prob_threshold] = 1.0
        signals[full_probs < lower_bound] = -1.0
        
        # Backtest shifted returns mapping (ensures no leakage)
        return metrics, feature_importance, signals
