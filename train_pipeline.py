import os
import logging
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score

# Configure logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class ModelTrainingPipeline:
    """Production-grade ML training pipeline with feature scaling, temporal splits, and metric reports."""
    
    def __init__(self, data_path: str):
        self.data_path = data_path
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Missing dataset at expected path: {data_path}")
            
    def load_and_preprocess(self, lag_count: int = 5) -> Tuple[pd.DataFrame, list, str]:
        """Reads CSV dataset from disk, engineers lag features, and constructs target variable."""
        logger.info(f"Loading dataset from: {self.data_path}")
        df = pd.read_csv(self.data_path, index_col="Date", parse_dates=True)
        
        # Calculate daily log returns
        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        
        features_list = []
        
        # 1. Generate return lags
        for lag in range(1, lag_count + 1):
            col_name = f"Lag_{lag}_Return"
            df[col_name] = df['Log_Returns'].shift(lag)
            features_list.append(col_name)
            
        # 2. Rolling price momentum
        df['Momentum_Ratio'] = (df['Close'] / df['Close'].rolling(window=15).mean() - 1).fillna(0.0)
        features_list.append('Momentum_Ratio')
        
        # 3. Rolling volatility
        df['Rolling_Vol'] = df['Log_Returns'].rolling(window=15).std().fillna(0.0)
        features_list.append('Rolling_Vol')
        
        # Target: 1 if tomorrow's log return is positive, else 0
        df['Target_Direction'] = np.where(df['Log_Returns'].shift(-1) > 0, 1, 0)
        
        # Clean features and target rows
        df = df.dropna(subset=features_list + ['Target_Direction'])
        
        logger.info(f"Feature construction complete. Feature count: {len(features_list)}. Total samples: {df.shape[0]}")
        return df, features_list, 'Target_Direction'

    def run_training_cycle(self, lag_count: int = 5, train_pct: float = 0.60, val_pct: float = 0.20) -> Dict[str, Any]:
        """Splits data chronologically, standardizes features, fits Random Forest, and returns metrics."""
        # Load and build features
        df, features, target = self.load_and_preprocess(lag_count=lag_count)
        
        X = df[features]
        y = df[target]
        
        # Calculate split indices for chronological partitioning
        total_rows = len(df)
        train_end = int(total_rows * train_pct)
        val_end = int(total_rows * (train_pct + val_pct))
        
        # Temporal partitioning to avoid lookahead contamination
        X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
        X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
        X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]
        
        logger.info(f"Chronological split sizes: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        
        # Standardize features using training mean and variance
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        
        # Train production-grade Random Forest Classifier
        logger.info("Fitting RandomForestClassifier on scaled training matrices...")
        model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
        model.fit(X_train_scaled, y_train)
        
        # Predict on validation and test sets
        val_preds = model.predict(X_val_scaled)
        test_preds = model.predict(X_test_scaled)
        
        # Evaluate model performance
        val_acc = accuracy_score(y_val, val_preds)
        test_acc = accuracy_score(y_test, test_preds)
        test_f1 = f1_score(y_test, test_preds)
        
        logger.info(f"Out-of-Sample Validation Accuracy: {val_acc*100:.2f}%")
        logger.info(f"Out-of-Sample Test Accuracy:       {test_acc*100:.2f}%")
        logger.info(f"Out-of-Sample Test F1-Score:        {test_f1:.3f}")
        
        print("\n--- Out-of-Sample Classification Report (Test Set) ---")
        print(classification_report(y_test, test_preds, target_names=["DOWN", "UP"]))
        
        print("--- Confusion Matrix (Test Set) ---")
        print(confusion_matrix(y_test, test_preds))
        
        # Return results dict
        return {
            "model": model,
            "scaler": scaler,
            "validation_accuracy": val_acc,
            "test_accuracy": test_acc,
            "test_f1": test_f1,
            "feature_importances": dict(zip(features, model.feature_importances_))
        }

if __name__ == "__main__":
    # Execute training cycle on harvested SPY raw file
    data_file = "project_dataset/SPY_raw.csv"
    if not os.path.exists(data_file):
        logger.error(f"Please run data_pipeline.py first to harvest raw files for: {data_file}")
    else:
        pipeline = ModelTrainingPipeline(data_file)
        pipeline.run_training_cycle()
