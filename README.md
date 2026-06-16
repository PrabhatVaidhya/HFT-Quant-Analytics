# 📊 High-Performance Quantitative Engineering Terminal & ML Pipeline

A professional-grade quantitative backtesting terminal, real-time stream telemetry tracker, and automated machine learning strategy training pipeline. 

The system provides a unified interface incorporating batch vector backtesters (with Volatility Sizing and downside risk indices), live double-ended queue data parsers, and chronological machine learning signal generators.

---

## 🛠️ System Architecture & Features

### 1. Vectorized Historical Backtester (`quant_engine.py`)
Executes matrix operations down pricing tensors without slow row-by-row python loops:
*   **Volatility Sizing**: Scales position sizes dynamically inverse to historical asset volatility, clipping max leverage at $2.0x$:
    $$\text{Position Scale}_t = \min\left(2.0, \frac{\text{Target Volatility}}{\sigma_{\text{rolling}, t}}\right)$$
*   **Transaction Costs Adjuster**: Automatically deducts custom commission and slippage matrix adjustments on every position transition.
*   **Hedge Fund Risk Metrics**: Calculates out-of-sample **Sharpe Ratio**, **Sortino Ratio** (downside deviation), **Calmar Ratio** (return vs max drawdown), **Max Drawdown Duration (days)**, and **Value at Risk (95% Daily VaR)**.
*   **Monthly Performance Heatmap**: Color-scales year-over-month performance returns.
*   **Custom CSV Ingestion**: standardizes and executes backtests on custom offline datasets (like Kaggle or database exports).

### 2. Supervised Machine Learning Strategist (`ml_model.py`)
Applies predictive modeling to classify market return directions:
*   **Feature Engineering**: Constructs return lags, rolling asset volatility, Momentum (Close/MA), and Volume ratio features.
*   **Chronological Split**: Segregates data into Train (60%), Validation (20%), and Test (20%) sets sequentially to avoid temporal data leakage.
*   **Supervised Classifiers**: Trains Random Forest and Logistic Regression models.
*   **Model explainability**: Renders out-of-sample metrics (Accuracy, Precision, F1-Score) and feature weight importances.

### 3. Live Telemetry Stream Engine (`stream_processor.py`)
Handles continuous event loops with a bounded memory footprint:
*   **Double-Ended Queue (deque)**: Bounded buffer queue handles high-frequency ticks with $O(1)$ item eviction.
*   **Online Correlation Estimator**: Updates Pearson correlation ($r_{AB}$) of returns in real-time using an exponentially decaying moving covariance, bypassing slow array traversals:
    $$\text{Correlation}_t = \frac{\text{Cov}_t(X, Y)}{\sqrt{\text{Var}_t(X) \times \text{Var}_t(Y)}}$$
*   **Bivariate GBM Simulation**: Generates two asset pricing streams coupled with a target correlation coefficient ($\rho$).

### 4. Automated Harvesting Pipeline (`data_pipeline.py` & `train_pipeline.py`)
*   **`data_pipeline.py`**: Standalone scraper that downloads prices using yfinance with backoff retries, sanitizes corrupted prices/volumes, and saves them to `project_dataset/`.
*   **`train_pipeline.py`**: Reads local harvested datasets, normalizes features via `StandardScaler`, fits the classifier, and prints confusion matrices.

---

## 💻 Tech Stack
*   **Core**: Python 3.10+
*   **Data Science**: Pandas, NumPy, Scikit-learn
*   **Visualization**: Plotly, Streamlit
*   **Data Feeds**: yfinance API

---

## 🚀 Installation & Running

### 1. Clone & Install Dependencies
```bash
git clone <your-github-repository-url>
cd project2
pip install -r requirements.txt
```

### 2. Run the Cyberpunk Terminal Dashboard
Launch the web interface bound to localhost on port 8505:
```bash
python -m streamlit run app.py --server.address localhost --server.port 8505
```

### 3. Run the Standalone ML Harvesting Pipeline
```bash
# Harvest SPY data matrix to project_dataset/
python data_pipeline.py

# Ingest, scale, train model, and evaluate
python train_pipeline.py
```
# HFT-Quant-Analytics
