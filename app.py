import streamlit as st
import pandas as pd
import numpy as np
import datetime
import time
import plotly.graph_objects as go
from collections import deque
from quant_engine import QuantitativeEngine
from stream_processor import RealTimeDataPipeline
from ml_model import MachineLearningStrategy

# Page Config
st.set_page_config(page_title="HFT Quant Analytics & Stream Terminal", layout="wide", initial_sidebar_state="expanded")

# Injected Cyberpunk CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;600;700&family=JetBrains+Mono:wght@300;400;700&display=swap');

    /* Overall body */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #05050A !important;
        background-image: 
            radial-gradient(at 0% 0%, rgba(20, 20, 35, 0.4) 0px, transparent 50%),
            radial-gradient(at 50% 0%, rgba(102, 252, 241, 0.03) 0px, transparent 50%),
            radial-gradient(at 100% 100%, rgba(167, 139, 250, 0.03) 0px, transparent 50%) !important;
        color: #E2E8F0 !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }
    
    /* Typography override */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -0.5px !important;
    }
    
    code, pre, .metric-val {
        font-family: 'JetBrains Mono', monospace !important;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0A0A10 !important;
        border-right: 1px solid rgba(102, 252, 241, 0.1) !important;
        box-shadow: 5px 0 30px rgba(0,0,0,0.8) !important;
    }
    
    /* Custom Telemetry Card Grid */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 20px;
        margin-bottom: 25px;
    }
    
    .metric-card {
        background: rgba(18, 18, 26, 0.75) !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        border: 1px solid rgba(102, 252, 241, 0.12) !important;
        border-left: 4px solid #66FCF1 !important;
        border-radius: 8px !important;
        padding: 18px 20px !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.5) !important;
        transition: all 0.4s cubic-bezier(0.165, 0.84, 0.44, 1) !important;
        position: relative;
        overflow: hidden;
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(102, 252, 241, 0.03), transparent);
        transition: 0.5s;
    }
    
    .metric-card:hover::before {
        left: 100%;
    }
    
    .metric-card:hover {
        border-color: #66FCF1 !important;
        box-shadow: 0 12px 40px 0 rgba(102, 252, 241, 0.12) !important;
        transform: translateY(-3px) !important;
    }
    
    .metric-card.stream {
        border-left: 4px solid #A78BFA !important;
        border-color: rgba(167, 139, 250, 0.12) !important;
    }
    
    .metric-card.stream:hover {
        border-color: #A78BFA !important;
        box-shadow: 0 12px 40px 0 rgba(167, 139, 250, 0.12) !important;
    }
    
    .metric-title {
        font-size: 10px !important;
        color: #94A3B8 !important;
        text-transform: uppercase !important;
        letter-spacing: 1.5px !important;
        font-weight: 600 !important;
        margin-bottom: 8px !important;
    }
    
    .metric-val {
        font-size: 24px !important;
        font-weight: 700 !important;
        color: #F8FAFC !important;
        text-shadow: 0 0 10px rgba(255,255,255,0.05) !important;
    }
    
    /* Glow highlights */
    .highlight-cyan { color: #66FCF1 !important; text-shadow: 0 0 15px rgba(102, 252, 241, 0.35) !important; }
    .highlight-purple { color: #A78BFA !important; text-shadow: 0 0 15px rgba(167, 139, 250, 0.35) !important; }
    .highlight-green { color: #10B981 !important; text-shadow: 0 0 15px rgba(16, 185, 129, 0.35) !important; }
    .highlight-red { color: #F43F5E !important; text-shadow: 0 0 15px rgba(244, 63, 94, 0.35) !important; }
    .highlight-gold { color: #FFD369 !important; text-shadow: 0 0 15px rgba(255, 211, 105, 0.35) !important; }
    
    /* Header Terminal block */
    .terminal-header {
        background: linear-gradient(90deg, rgba(20, 20, 35, 0.8) 0%, rgba(10, 10, 15, 0.8) 100%) !important;
        border: 1px solid rgba(102, 252, 241, 0.12) !important;
        border-radius: 10px !important;
        padding: 22px !important;
        margin-bottom: 25px !important;
        position: relative !important;
        box-shadow: 0 10px 30px rgba(0,0,0,0.5) !important;
    }
    
    .terminal-dot {
        height: 10px;
        width: 10px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 5px;
    }
    .dot-red { background-color: #F43F5E; box-shadow: 0 0 8px #F43F5E; }
    .dot-yellow { background-color: #FFD369; box-shadow: 0 0 8px #FFD369; }
    .dot-green { background-color: #10B981; box-shadow: 0 0 8px #10B981; }
    
    .terminal-title {
        font-size: 24px;
        font-weight: 700;
        margin-top: 12px;
        background: linear-gradient(90deg, #FFFFFF 0%, #66FCF1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.5px;
    }
    
    /* Button override */
    .stButton>button {
        background: linear-gradient(135deg, #1A1D24 0%, #101216 100%) !important;
        border: 1px solid rgba(102, 252, 241, 0.3) !important;
        color: #66FCF1 !important;
        border-radius: 6px !important;
        padding: 8px 20px !important;
        font-weight: 700 !important;
        letter-spacing: 0.5px !important;
        box-shadow: 0 4px 15px rgba(0,0,0,0.4) !important;
        transition: all 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
    }
    
    .stButton>button:hover {
        background: #66FCF1 !important;
        color: #05050A !important;
        border-color: #66FCF1 !important;
        box-shadow: 0 0 20px rgba(102, 252, 241, 0.6) !important;
        transform: scale(1.02) !important;
    }
    
    /* Tabs customization */
    .stTabs [data-baseweb="tab-list"] {
        background-color: rgba(20, 20, 30, 0.5) !important;
        padding: 5px !important;
        border-radius: 8px !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        backdrop-filter: blur(10px) !important;
        gap: 5px !important;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: transparent !important;
        border: 1px solid transparent !important;
        border-radius: 6px !important;
        color: #94A3B8 !important;
        padding: 8px 16px !important;
        font-weight: 600 !important;
        transition: all 0.3s !important;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        color: #66FCF1 !important;
        background-color: rgba(102, 252, 241, 0.03) !important;
    }
    
    .stTabs [aria-selected="true"] {
        color: #66FCF1 !important;
        border-color: rgba(102, 252, 241, 0.2) !important;
        background-color: rgba(102, 252, 241, 0.08) !important;
        box-shadow: 0 4px 15px rgba(102, 252, 241, 0.05) !important;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar Control Console
st.sidebar.title("🎛️ Quant Control Console")
st.sidebar.caption("Fine-tune algorithmic execution boundaries and network buffer configurations.")
st.sidebar.write("---")

paradigm = st.sidebar.radio(
    "Select Processing Paradigm",
    ["📊 Historical Vector Backtester", "📡 Live Telemetry Stream Engine"],
    index=0
)

# Shared or specific configuration controls
if paradigm == "📊 Historical Vector Backtester":
    st.sidebar.subheader("Asset Data Source")
    data_source = st.sidebar.selectbox(
        "Ingestion Source",
        ["🌐 Live Web API (Yahoo Finance)", "📁 Custom CSV Ingest (Kaggle/Custom)"]
    )
    
    uploaded_file = None
    uploaded_df = None
    
    if data_source == "🌐 Live Web API (Yahoo Finance)":
        ticker = st.sidebar.text_input("Asset Ticker Matrix Target", value="AAPL", help="yfinance ticker name (e.g. AAPL, SPY, BTC-USD)")
        resolution = st.sidebar.selectbox(
            "Data Matrix Resolution",
            options=["1d", "1h", "15m", "5m"],
            index=0
        )
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Upload CSV Financial Dataset", 
            type=["csv"], 
            help="Upload any pricing table (Kaggle/Offline). Must contain a Date column and Close or Price column."
        )
        if uploaded_file is not None:
            try:
                uploaded_df = pd.read_csv(uploaded_file)
                st.sidebar.info(f"Loaded CSV: {uploaded_df.shape[0]} rows, {uploaded_df.shape[1]} cols")
            except Exception as e:
                st.sidebar.error(f"Failed to read CSV file: {str(e)}")
        ticker = "Uploaded_CSV"
        resolution = "1d"
        
    # Time Horizon selection
    today = datetime.date.today()
    default_start = today - datetime.timedelta(days=365)
    start_date = st.sidebar.date_input("Start Horizon", default_start)
    end_date = st.sidebar.date_input("End Horizon", today)
    
    # Intraday limits adjustment
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    now_dt = pd.to_datetime(today)
    if data_source == "🌐 Live Web API (Yahoo Finance)":
        if resolution in ["5m", "15m"]:
            max_lookback = now_dt - datetime.timedelta(days=59)
            if start_dt < max_lookback:
                start_dt = max_lookback
                st.sidebar.warning(f"Adjusted start to {start_dt.strftime('%Y-%m-%d')} due to 60-day limit for {resolution} data.")
        elif resolution == "1h":
            max_lookback = now_dt - datetime.timedelta(days=729)
            if start_dt < max_lookback:
                start_dt = max_lookback
                st.sidebar.warning(f"Adjusted start to {start_dt.strftime('%Y-%m-%d')} due to 730-day limit for 1h data.")
            
    st.sidebar.write("---")
    st.sidebar.subheader("Mean Reversion Strategy Parameters")
    lookback = st.sidebar.slider("Statistical Window Size (Days/Bars)", min_value=5, max_value=120, value=20)
    entry_z = st.sidebar.slider("Z-Score Entry Trigger", min_value=1.0, max_value=4.0, value=2.0, step=0.1)
    exit_z = st.sidebar.slider("Z-Score Exit Target", min_value=0.0, max_value=2.0, value=0.5, step=0.1)
    
    st.sidebar.write("---")
    st.sidebar.subheader("Position Sizing Model")
    pos_sizing_option = st.sidebar.selectbox(
        "Sizing Algorithm", 
        ["Constant Sizing (1.0x)", "Volatility Targeting (Inverse Risk)"]
    )
    sizing_style = "constant" if "Constant" in pos_sizing_option else "volatility"
    target_vol = 0.15
    if sizing_style == "volatility":
        target_vol = st.sidebar.slider("Target Annualized Volatility (%)", min_value=5, max_value=50, value=15, step=1) / 100
        
    st.sidebar.write("---")
    st.sidebar.subheader("Structural Transaction Costs")
    comm_pct = st.sidebar.slider("Commission Per Trade (%)", min_value=0.0, max_value=1.0, value=0.05, step=0.01) / 100
    slip_pct = st.sidebar.slider("Slippage Per Trade (%)", min_value=0.0, max_value=1.0, value=0.02, step=0.01) / 100
    capital = st.sidebar.number_input("Initial Portfolio Equity ($)", min_value=1000.0, max_value=10000000.0, value=100000.0, step=1000.0)
    
    st.sidebar.write("---")
    st.sidebar.subheader("🤖 Machine Learning Strategy")
    ml_algo = st.sidebar.selectbox("Classifier Algorithm", ["Random Forest", "Logistic Regression"], index=0)
    ml_algo_type = "random_forest" if ml_algo == "Random Forest" else "logistic_regression"
    ml_train_split = st.sidebar.slider("Training Split (%)", min_value=50, max_value=90, value=70, step=5) / 100
    ml_lags = st.sidebar.slider("Feature Lags (Returns)", min_value=1, max_value=10, value=5)
    ml_prob_threshold = st.sidebar.slider("Probability Decision Threshold (%)", min_value=50, max_value=75, value=50, step=1) / 100

else:
    st.sidebar.subheader("Stream Telemetry Configuration")
    window_capacity = st.sidebar.slider("Sliding Window Buffer Size", min_value=10, max_value=200, value=50)
    sim_corr = st.sidebar.slider("Asset A & B Simulated Correlation", min_value=-1.0, max_value=1.0, value=0.60, step=0.05)
    polling_speed = st.sidebar.slider("Network Gap Simulation (sec)", min_value=0.05, max_value=1.5, value=0.15, step=0.05)
    
    st.sidebar.write("---")
    if st.sidebar.button("🗑️ Clear Stream History", use_container_width=True):
        st.session_state.stream_history = []
        st.session_state.stream_pipeline = RealTimeDataPipeline(window_capacity=window_capacity, target_corr=sim_corr)
        st.toast("Telemetry logs cleared.")

# MAIN INTERFACE RENDER
if paradigm == "📊 Historical Vector Backtester":
    st.markdown("""
    <div class="terminal-header">
        <div style="display: flex; align-items: center;">
            <span class="terminal-dot dot-red"></span>
            <span class="terminal-dot dot-yellow"></span>
            <span class="terminal-dot dot-green"></span>
            <span style="margin-left: 10px; font-size: 11px; color: #94A3B8; font-family: 'JetBrains Mono', monospace; text-transform: uppercase; letter-spacing: 2px;">Core.System.Shell // QuantTerminal v3.5</span>
        </div>
        <div class="terminal-title">📊 High-Performance Vectorized Backtesting Engine</div>
        <div style="margin-top: 10px; font-size: 14px; color: #94A3B8;">Engineered for sub-millisecond linear portfolio calculations and risk valuations.</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Execute historical backtest
    @st.cache_data(show_spinner=False)
    def run_engine_backtest(t, s, e, r, l, entry, exit, c, s_p, init_c, sizing, tgt_vol, external_csv_df=None):
        engine = QuantitativeEngine(t, s.strftime('%Y-%m-%d'), e.strftime('%Y-%m-%d'), r, init_c)
        df = engine.execute_mean_reversion_strategy(
            lookback=l, entry_z=entry, exit_z=exit, position_sizing=sizing, 
            target_volatility=tgt_vol, commission_rate=c, slippage_rate=s_p,
            external_df=external_csv_df
        )
        metrics = engine.calculate_performance_metrics(df, commission_rate=c, slippage_rate=s_p)
        return df, metrics

    with st.spinner("Downloading pricing tensors and executing backtesting matrix loops..."):
        try:
            if data_source == "📁 Custom CSV Ingest (Kaggle/Custom)" and uploaded_df is None:
                st.info("Drag and drop your offline CSV dataset (Kaggle, parquet dumps, database exports) into the sidebar uploader to run custom matrix computations.")
                st.stop()
                
            df, metrics = run_engine_backtest(
                ticker, start_dt, end_dt, resolution, lookback, entry_z, exit_z, 
                comm_pct, slip_pct, capital, sizing_style, target_vol, uploaded_df
            )
            
            # Setup custom metric grid (6-column)
            st.markdown(f"""
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-title">Portfolio Net Return</div>
                    <div class="metric-val highlight-green">+{metrics["Total_Return_Pct"]:.2f}%</div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">Sharpe Ratio (Ann)</div>
                    <div class="metric-val highlight-cyan">{metrics["Sharpe_Ratio"]:.2f}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">Sortino / Calmar</div>
                    <div class="metric-val highlight-gold">{metrics["Sortino_Ratio"]:.2f} / {metrics["Calmar_Ratio"]:.2f}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">Max DD & Duration</div>
                    <div class="metric-val highlight-red">{metrics["Max_Drawdown_Pct"]:.2f}% <span style='font-size:12px;color:#94A3B8;'>({metrics["Max_Drawdown_Duration_Days"]}d)</span></div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">Historical VaR (95%)</div>
                    <div class="metric-val highlight-purple">{metrics["VaR_95_Pct"]:.2f}%</div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">Alpha & Beta</div>
                    <div class="metric-val highlight-cyan">{metrics["Alpha_Pct"]:.1f}% / {metrics["Beta"]:.2f}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.write(" ")
            
            # Sub-panel tabs
            tab1, tab2, tab_ml, tab3, tab4, tab5 = st.tabs([
                "📈 Equity Curves", 
                "📅 Monthly Performance Grid",
                "🤖 Machine Learning Strategy",
                "🔍 Strategy Indicators & Entry Points", 
                "📋 Transaction Audit Log", 
                "💾 Raw Matrix Data"
            ])
            
            with tab1:
                col_chart, col_stats = st.columns([3, 1])
                with col_chart:
                    # Equity Curve plot
                    fig_eq = go.Figure()
                    fig_eq.add_trace(go.Scatter(x=df.index, y=df['Cumulative_Strategy'], name="Strategy Equity (Adjusted)", line=dict(color='#66FCF1', width=2.5)))
                    fig_eq.add_trace(go.Scatter(x=df.index, y=df['Cumulative_Market'], name="Benchmark Market (Buy & Hold)", line=dict(color='#94A3B8', width=1.5, dash='dash')))
                    
                    fig_eq.update_layout(
                        title="Equity Curve Simulation (Cumulative Portfolio Growth)",
                        template="plotly_dark",
                        plot_bgcolor='#0B0C10',
                        paper_bgcolor='#08080C',
                        xaxis=dict(showgrid=False),
                        yaxis=dict(showgrid=True, gridcolor='#1F2833'),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                    )
                    st.plotly_chart(fig_eq, use_container_width=True)
                    
                    # Underwater Drawdown chart
                    running_max = df['Cumulative_Strategy'].cummax()
                    drawdowns = (df['Cumulative_Strategy'] - running_max) / running_max * 100
                    
                    fig_dd = go.Figure()
                    fig_dd.add_trace(go.Scatter(x=df.index, y=drawdowns, fill='tozeroy', fillcolor='rgba(244, 63, 94, 0.15)', name="Strategy Drawdown", line=dict(color='#F43F5E', width=1.5)))
                    fig_dd.update_layout(
                        title="Strategy Drawdown History (Underwater curve)",
                        template="plotly_dark",
                        plot_bgcolor='#0B0C10',
                        paper_bgcolor='#08080C',
                        xaxis=dict(showgrid=False),
                        yaxis=dict(showgrid=True, gridcolor='#1F2833', ticksuffix="%"),
                        height=200
                    )
                    st.plotly_chart(fig_dd, use_container_width=True)
                    
                with col_stats:
                    st.subheader("Performance Breakdown")
                    st.write(" ")
                    st.markdown(f"**Final Equity Value:** ${metrics['Final_Value']:,.2f}")
                    st.markdown(f"**Total Return (Strategy):** {metrics['Total_Return_Pct']:.2f}%")
                    st.markdown(f"**Total Return (Benchmark):** {metrics['Market_Return_Pct']:.2f}%")
                    st.markdown(f"**Annualized Volatility:** {metrics['Volatility_Pct']:.2f}%")
                    st.markdown(f"**Sharpe Ratio:** {metrics['Sharpe_Ratio']:.2f}")
                    st.markdown(f"**Sortino Ratio:** {metrics['Sortino_Ratio']:.2f}")
                    st.markdown(f"**Calmar Ratio:** {metrics['Calmar_Ratio']:.2f}")
                    st.markdown(f"**Max DD Duration:** {metrics['Max_Drawdown_Duration_Days']} calendar days")
                    st.markdown(f"**VaR 95% (Daily):** {metrics['VaR_95_Pct']:.2f}%")
                    st.markdown(f"**System Alpha / Beta:** {metrics['Alpha_Pct']:.2f}% / {metrics['Beta']:.2f}")
                    st.write("---")
                    st.markdown(f"**Total Executed Trades:** {metrics['Total_Trades']}")
                    st.markdown(f"**Strategy Win Rate:** {metrics['Win_Rate_Pct']:.1f}%")
                    st.markdown(f"**System Profit Factor:** {metrics['Profit_Factor']:.2f}")

            with tab2:
                # Monthly return heatmap function
                def plot_monthly_heatmap(df):
                    monthly_log_returns = df['Strategy_Returns'].groupby([df.index.year, df.index.month]).sum()
                    monthly_returns = (np.exp(monthly_log_returns) - 1) * 100
                    monthly_returns = monthly_returns.unstack()
                    
                    month_names = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun', 
                                   7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec'}
                    monthly_returns = monthly_returns.rename(columns=month_names)
                    
                    # Ensure all months are present
                    for m in month_names.values():
                        if m not in monthly_returns.columns:
                            monthly_returns[m] = np.nan
                            
                    monthly_returns = monthly_returns[['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']]
                    
                    fig = go.Figure(data=go.Heatmap(
                        z=monthly_returns.values,
                        x=monthly_returns.columns,
                        y=monthly_returns.index.astype(str),
                        colorscale=[[0, '#F43F5E'], [0.5, '#12131A'], [1, '#10B981']],
                        zmid=0,
                        text=np.round(monthly_returns.values, 2),
                        texttemplate="%{text}%",
                        hoverongaps=False,
                        colorbar=dict(title="Return %", ticksuffix="%")
                    ))
                    fig.update_layout(
                        title="Monthly Return Allocation Matrix (Net Fees %)",
                        template="plotly_dark",
                        plot_bgcolor='#0B0C10',
                        paper_bgcolor='#08080C',
                        margin=dict(l=50, r=20, t=50, b=20),
                        height=280
                    )
                    return fig
                
                try:
                    heatmap_fig = plot_monthly_heatmap(df)
                    st.plotly_chart(heatmap_fig, use_container_width=True)
                except Exception as ex:
                    st.info("Insufficient timeline density to build month performance matrices. Extend Start/End Horizons.")

            with tab_ml:
                st.subheader("🤖 Machine Learning Strategy Training Console")
                st.write("Constructs return lags, volatility, and momentum features to train supervised classifiers predicting tomorrow's direction.")
                
                if len(df) < 30:
                    st.warning("Insufficient pricing rows to train model. Increase your Backtest Horizon in the sidebar.")
                else:
                    try:
                        # Instantiate ML strategy
                        ml = MachineLearningStrategy(df, model_type=ml_algo_type, train_split=ml_train_split, lag_count=ml_lags)
                        
                        # Train & predict
                        with st.spinner("Engineering features and training model classifier..."):
                            ml_metrics, feat_imp, ml_signals = ml.train_and_predict(prob_threshold=ml_prob_threshold)
                            
                        # Run vector backtest for ML strategy
                        df['ML_Position'] = ml_signals.reindex(df.index).fillna(0.0)
                        df['ML_Position_Change'] = df['ML_Position'].diff().abs().fillna(df['ML_Position'].abs())
                        df['ML_Transaction_Cost'] = df['ML_Position_Change'] * (comm_pct + slip_pct)
                        df['ML_Strategy_Returns'] = df['ML_Position'].shift(1) * df['Log_Returns'] - df['ML_Transaction_Cost']
                        df['ML_Cumulative_Strategy'] = np.exp(df['ML_Strategy_Returns'].fillna(0).cumsum()) * capital
                        
                        # Calculate annualization factor
                        if len(df) > 1:
                            time_diff = df.index[-1] - df.index[0]
                            years = time_diff.days / 365.25
                            annual_factor = len(df) / years if years > 0 else 252.0
                        else:
                            annual_factor = 252.0
                            
                        # Calculate ML Sharpe
                        ml_mean = df['ML_Strategy_Returns'].mean()
                        ml_std = df['ML_Strategy_Returns'].std()
                        ml_sharpe = (ml_mean / ml_std) * np.sqrt(annual_factor) if ml_std > 0 else 0.0
                        ml_total_return = ((df['ML_Cumulative_Strategy'].iloc[-1] / capital) - 1) * 100
                        
                        # Display ML training statistics
                        mc1, mc2, mc3, mc4 = st.columns(4)
                        with mc1:
                            st.markdown(f'<div class="metric-card stream"><div class="metric-title">Test Set Accuracy</div><div class="metric-val highlight-purple">{ml_metrics["accuracy"]*100:.2f}%</div></div>', unsafe_allow_html=True)
                        with mc2:
                            st.markdown(f'<div class="metric-card stream"><div class="metric-title">Test Set Precision</div><div class="metric-val highlight-cyan">{ml_metrics["precision"]*100:.2f}%</div></div>', unsafe_allow_html=True)
                        with mc3:
                            st.markdown(f'<div class="metric-card stream"><div class="metric-title">ML Net Return</div><div class="metric-val highlight-green">+{ml_total_return:.2f}%</div></div>', unsafe_allow_html=True)
                        with mc4:
                            st.markdown(f'<div class="metric-card stream"><div class="metric-title">ML Sharpe Ratio</div><div class="metric-val highlight-gold">{ml_sharpe:.2f}</div></div>', unsafe_allow_html=True)
                            
                        col_ml_plot, col_ml_imp = st.columns([2, 1])
                        
                        with col_ml_plot:
                            fig_ml = go.Figure()
                            fig_ml.add_trace(go.Scatter(x=df.index, y=df['ML_Cumulative_Strategy'], name="Machine Learning Strategy", line=dict(color='#A78BFA', width=2.5)))
                            fig_ml.add_trace(go.Scatter(x=df.index, y=df['Cumulative_Strategy'], name="Standard Mean Reversion", line=dict(color='#66FCF1', width=1.5)))
                            fig_ml.add_trace(go.Scatter(x=df.index, y=df['Cumulative_Market'], name="Benchmark Market (Buy & Hold)", line=dict(color='#94A3B8', width=1.2, dash='dash')))
                            
                            fig_ml.update_layout(
                                title="Machine Learning vs Traditional Strategies",
                                template="plotly_dark",
                                plot_bgcolor='#0B0C10',
                                paper_bgcolor='#08080C',
                                xaxis=dict(showgrid=False),
                                yaxis=dict(showgrid=True, gridcolor='#1F2833'),
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                            )
                            st.plotly_chart(fig_ml, use_container_width=True)
                            
                        with col_ml_imp:
                            feat_df = pd.DataFrame(list(feat_imp.items()), columns=["Feature", "Importance"]).sort_values(by="Importance", ascending=True)
                            
                            fig_imp = go.Figure(go.Bar(
                                x=feat_df["Importance"],
                                y=feat_df["Feature"],
                                orientation='h',
                                marker=dict(color='#A78BFA')
                            ))
                            fig_imp.update_layout(
                                title="Feature Importance / Model Weights",
                                template="plotly_dark",
                                plot_bgcolor='#0B0C10',
                                paper_bgcolor='#08080C',
                                margin=dict(l=120, r=20, t=40, b=20),
                                height=300
                            )
                            st.plotly_chart(fig_imp, use_container_width=True)
                            
                    except Exception as e:
                        st.error(f"Machine Learning Training Error: {str(e)}")

            with tab3:
                # Primary price chart with signals
                fig_sig = go.Figure()
                fig_sig.add_trace(go.Scatter(x=df.index, y=df['Close'], name="Asset Close Price", line=dict(color='#E2E8F0', width=1.5)))
                fig_sig.add_trace(go.Scatter(x=df.index, y=df['Rolling_Mean'], name=f"Rolling MA ({lookback} bars)", line=dict(color='#FFD369', width=1, dash='dot')))
                
                # Buy & Sell triggers
                df['Upper_Band'] = df['Rolling_Mean'] + (entry_z * df['Rolling_Std'])
                df['Lower_Band'] = df['Rolling_Mean'] - (entry_z * df['Rolling_Std'])
                
                fig_sig.add_trace(go.Scatter(x=df.index, y=df['Upper_Band'], name=f"Upper Entry (+{entry_z}σ)", line=dict(color='#F43F5E', width=1, dash='dash')))
                fig_sig.add_trace(go.Scatter(x=df.index, y=df['Lower_Band'], name=f"Lower Entry (-{entry_z}σ)", line=dict(color='#10B981', width=1, dash='dash')))
                
                # Plot trade entries
                buy_sig = df[df['Position'].diff() > 0]
                sell_sig = df[df['Position'].diff() < 0]
                
                fig_sig.add_trace(go.Scatter(
                    x=buy_sig.index, y=buy_sig['Close'], mode='markers', name='Entry Long / Exit Short',
                    marker=dict(symbol='triangle-up', size=10, color='#10B981', line=dict(width=1, color='#FFFFFF'))
                ))
                fig_sig.add_trace(go.Scatter(
                    x=sell_sig.index, y=sell_sig['Close'], mode='markers', name='Entry Short / Exit Long',
                    marker=dict(symbol='triangle-down', size=10, color='#F43F5E', line=dict(width=1, color='#FFFFFF'))
                ))
                
                fig_sig.update_layout(
                    title="Asset Price & Mean Reversion Channel",
                    template="plotly_dark",
                    plot_bgcolor='#0B0C10',
                    paper_bgcolor='#08080C',
                    xaxis=dict(showgrid=False),
                    yaxis=dict(showgrid=True, gridcolor='#1F2833'),
                    height=380
                )
                st.plotly_chart(fig_sig, use_container_width=True)
                
                # Z-Score sub-panel
                fig_z = go.Figure()
                fig_z.add_trace(go.Scatter(x=df.index, y=df['Z_Score'], name="Z-Score path", line=dict(color='#66FCF1', width=1.5)))
                fig_z.add_shape(type="line", x0=df.index[0], y0=entry_z, x1=df.index[-1], y1=entry_z, line=dict(color='#F43F5E', width=1.5, dash='dash'))
                fig_z.add_shape(type="line", x0=df.index[0], y0=-entry_z, x1=df.index[-1], y1=-entry_z, line=dict(color='#10B981', width=1.5, dash='dash'))
                fig_z.add_shape(type="line", x0=df.index[0], y0=exit_z, x1=df.index[-1], y1=exit_z, line=dict(color='#FFD369', width=1, dash='dot'))
                fig_z.add_shape(type="line", x0=df.index[0], y0=-exit_z, x1=df.index[-1], y1=-exit_z, line=dict(color='#FFD369', width=1, dash='dot'))
                fig_z.add_shape(type="line", x0=df.index[0], y0=0, x1=df.index[-1], y1=0, line=dict(color='#94A3B8', width=1))
                
                fig_z.update_layout(
                    title="Z-Score Trajectory vs Signal Thresholds",
                    template="plotly_dark",
                    plot_bgcolor='#0B0C10',
                    paper_bgcolor='#08080C',
                    xaxis=dict(showgrid=False),
                    yaxis=dict(showgrid=True, gridcolor='#1F2833'),
                    height=200
                )
                st.plotly_chart(fig_z, use_container_width=True)

            with tab4:
                st.subheader("Audit Trail: Executed Positions")
                logs = metrics['Trades_Log']
                if len(logs) > 0:
                    trade_df = pd.DataFrame(logs)
                    
                    # Backup clean float columns for CSV exporting
                    csv_df = trade_df.copy()
                    
                    # format display columns
                    trade_df['entry_price'] = trade_df['entry_price'].map(lambda x: f"${x:.2f}")
                    trade_df['exit_price'] = trade_df['exit_price'].map(lambda x: f"${x:.2f}")
                    trade_df['return'] = trade_df['return'].map(lambda x: f"{x * 100:+.2f}%")
                    trade_df['net_profit'] = trade_df['net_profit'].map(lambda x: f"${x:,.2f}")
                    trade_df['cost'] = trade_df['cost'].map(lambda x: f"{x * 100:.2f}%")
                    
                    st.dataframe(trade_df, use_container_width=True, hide_index=True)
                    
                    csv = csv_df.to_csv(index=False)
                    display_name = uploaded_file.name.replace(".csv", "") if uploaded_file is not None else ticker
                    st.download_button(
                        label="📥 Download Audit Log (CSV)",
                        data=csv,
                        file_name=f"quant_trade_log_{display_name}_{resolution}.csv",
                        mime="text/csv"
                    )
                else:
                    st.info("No trades were triggered during this backtest window. Adjust Z-Score thresholds or lookback parameters.")

            with tab5:
                st.subheader("Raw Mathematical Vectors")
                st.dataframe(df, use_container_width=True)

        except Exception as ex:
            st.error(f"Execution Error: {str(ex)}")
            st.info("Ensure the asset ticker exists and matches Yahoo Finance notation (e.g. MSFT, BTC-USD).")

else:
    st.markdown("""
    <div class="terminal-header">
        <div style="display: flex; align-items: center;">
            <span class="terminal-dot dot-red"></span>
            <span class="terminal-dot dot-yellow"></span>
            <span class="terminal-dot dot-green"></span>
            <span style="margin-left: 10px; font-size: 11px; color: #94A3B8; font-family: 'JetBrains Mono', monospace; text-transform: uppercase; letter-spacing: 2px;">Stream.Parser.Log // LiveTracker v1.2</span>
        </div>
        <div class="terminal-title">📡 Asynchronous Distributed Stream Processing Engine</div>
        <div style="margin-top: 10px; font-size: 14px; color: #94A3B8;">Ingesting high-frequency price events and calculating online co-movement estimators in real-time.</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Layout Allocations
    col_metrics, col_chart = st.columns([1, 2])
    
    with col_metrics:
        st.subheader("📊 System Telemetry")
        t_m1 = st.empty()
        t_m2 = st.empty()
        t_m3 = st.empty()
        
        # State Management
        if "streaming_active" not in st.session_state:
            st.session_state.streaming_active = False
        if "stream_pipeline" not in st.session_state:
            st.session_state.stream_pipeline = RealTimeDataPipeline(window_capacity=window_capacity, target_corr=sim_corr)
        if "stream_history" not in st.session_state:
            st.session_state.stream_history = []
            
        # Update pipeline configuration if parameters changed
        if st.session_state.stream_pipeline.target_corr != sim_corr:
            st.session_state.stream_pipeline.target_corr = sim_corr
            
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("▶️ Run Stream", use_container_width=True):
                st.session_state.streaming_active = True
        with col_btn2:
            if st.button("⏸️ Pause", use_container_width=True):
                st.session_state.streaming_active = False
                st.rerun()

    with col_chart:
        st.subheader("📈 Live Multi-Asset Telemetry View")
        chart_placeholder = st.empty()
        correlation_chart_placeholder = st.empty()
        
    # Render static states
    hist = st.session_state.stream_history
    if len(hist) > 0:
        df_log = pd.DataFrame(hist[-50:])
        last_item = hist[-1]
        
        t_m1.markdown(f'<div class="metric-card stream"><div class="metric-title">Ingested Throughput Count</div><div class="metric-val highlight-purple">{len(st.session_state.stream_pipeline.stream_buffer) + st.session_state.stream_pipeline.total_processed_events} events</div></div>', unsafe_allow_html=True)
        t_m2.markdown(f'<div class="metric-card stream"><div class="metric-title">Sliding Window VWAP (A)</div><div class="metric-val highlight-cyan">${last_item["VWAP_A"]:.4f}</div></div>', unsafe_allow_html=True)
        t_m3.markdown(f'<div class="metric-card stream"><div class="metric-title">Online Correlation (r_AB)</div><div class="metric-val highlight-gold">{last_item["Correlation"]:.3f}</div></div>', unsafe_allow_html=True)
        
        # Dual-Asset Normalized prices chart
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_log["Time"], y=df_log["Price_A_Norm"], name="Asset A (Normalized)", line=dict(color='#66FCF1', width=2)))
        fig.add_trace(go.Scatter(x=df_log["Time"], y=df_log["Price_B_Norm"], name="Asset B (Normalized)", line=dict(color='#94A3B8', width=1.5, dash='dash')))
        fig.update_layout(
            title="Normalized Assets Pricing Paths (Indexed to 1.0)",
            template="plotly_dark",
            plot_bgcolor='#08080C',
            paper_bgcolor='#08080C',
            margin=dict(l=20, r=20, t=40, b=20),
            height=300,
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='#1F2833'),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        chart_placeholder.plotly_chart(fig, use_container_width=True)
        
        # Real-time Pearson Correlation chart
        fig_c = go.Figure()
        fig_c.add_trace(go.Scatter(x=df_log["Time"], y=df_log["Correlation"], name="Online Pearson Correlation", line=dict(color='#A78BFA', width=2)))
        fig_c.add_shape(type="line", x0=df_log["Time"].iloc[0], y0=sim_corr, x1=df_log["Time"].iloc[-1], y1=sim_corr, line=dict(color='#FFD369', width=1, dash='dot'), name="Simulation Target")
        fig_c.update_layout(
            title="Online Pearson Correlation Estimator Convergence",
            template="plotly_dark",
            plot_bgcolor='#08080C',
            paper_bgcolor='#08080C',
            margin=dict(l=20, r=20, t=40, b=20),
            height=200,
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='#1F2833', range=[-1.1, 1.1])
        )
        correlation_chart_placeholder.plotly_chart(fig_c, use_container_width=True)
    else:
        # Default empty views
        t_m1.markdown('<div class="metric-card stream"><div class="metric-title">Ingested Throughput Count</div><div class="metric-val highlight-purple">0 events</div></div>', unsafe_allow_html=True)
        t_m2.markdown('<div class="metric-card stream"><div class="metric-title">Sliding Window VWAP (A)</div><div class="metric-val highlight-cyan">$0.0000</div></div>', unsafe_allow_html=True)
        t_m3.markdown('<div class="metric-card stream"><div class="metric-title">Online Correlation (r_AB)</div><div class="metric-val highlight-gold">0.000</div></div>', unsafe_allow_html=True)
        chart_placeholder.info("Click 'Run Stream' to initialize the asynchronous event loop and stream real-time price matrices.")

    # Execution Loop for active stream
    if st.session_state.streaming_active:
        pipeline = st.session_state.stream_pipeline
        
        # Sync buffer configuration
        if pipeline.stream_buffer.maxlen != window_capacity:
            pipeline.stream_buffer = deque(list(pipeline.stream_buffer), maxlen=window_capacity)
            
        while st.session_state.streaming_active:
            # Ingest & process frame
            tick = pipeline.ingest_live_tick()
            metrics = pipeline.process_stream_frame(tick)
            
            # Record timeline
            timestamp_dt = datetime.datetime.fromtimestamp(tick["timestamp"])
            
            # Normalize prices to initial values of the current stream window for comparison
            # Price Norm = Current Price / Start Price of the window
            if len(st.session_state.stream_history) == 0:
                start_p_a = tick["price_a"]
                start_p_b = tick["price_b"]
            else:
                start_p_a = st.session_state.stream_history[0].get("Initial_Price_A", tick["price_a"])
                start_p_b = st.session_state.stream_history[0].get("Initial_Price_B", tick["price_b"])
                
            st.session_state.stream_history.append({
                "Time": timestamp_dt,
                "Price_A": tick["price_a"],
                "Price_B": tick["price_b"],
                "Price_A_Norm": tick["price_a"] / start_p_a,
                "Price_B_Norm": tick["price_b"] / start_p_b,
                "Initial_Price_A": start_p_a,
                "Initial_Price_B": start_p_b,
                "VWAP_A": metrics["vwap_a"],
                "Correlation": metrics["online_correlation"]
            })
            
            # Slice trailing items
            df_log = pd.DataFrame(st.session_state.stream_history[-50:])
            
            # Dynamic updates
            t_m1.markdown(f'<div class="metric-card stream"><div class="metric-title">Ingested Throughput Count</div><div class="metric-val highlight-purple">{tick["event_id"]} events</div></div>', unsafe_allow_html=True)
            t_m2.markdown(f'<div class="metric-card stream"><div class="metric-title">Sliding Window VWAP (A)</div><div class="metric-val highlight-cyan">${metrics["vwap_a"]:.4f}</div></div>', unsafe_allow_html=True)
            t_m3.markdown(f'<div class="metric-card stream"><div class="metric-title">Online Correlation (r_AB)</div><div class="metric-val highlight-gold">{metrics["online_correlation"]:.3f}</div></div>', unsafe_allow_html=True)
            
            # Render dual Normalized price chart
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df_log["Time"], y=df_log["Price_A_Norm"], name="Asset A (Normalized)", line=dict(color='#66FCF1', width=2)))
            fig.add_trace(go.Scatter(x=df_log["Time"], y=df_log["Price_B_Norm"], name="Asset B (Normalized)", line=dict(color='#94A3B8', width=1.5, dash='dash')))
            fig.update_layout(
                title="Normalized Assets Pricing Paths (Indexed to 1.0)",
                template="plotly_dark",
                plot_bgcolor='#08080C',
                paper_bgcolor='#08080C',
                margin=dict(l=20, r=20, t=40, b=20),
                height=300,
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='#1F2833'),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            chart_placeholder.plotly_chart(fig, use_container_width=True, key=f"stream_price_{tick['event_id']}")
            
            # Render correlation chart
            fig_c = go.Figure()
            fig_c.add_trace(go.Scatter(x=df_log["Time"], y=df_log["Correlation"], name="Online Pearson Correlation", line=dict(color='#A78BFA', width=2)))
            fig_c.add_shape(type="line", x0=df_log["Time"].iloc[0], y0=sim_corr, x1=df_log["Time"].iloc[-1], y1=sim_corr, line=dict(color='#FFD369', width=1, dash='dot'))
            fig_c.update_layout(
                title="Online Pearson Correlation Estimator Convergence",
                template="plotly_dark",
                plot_bgcolor='#08080C',
                paper_bgcolor='#08080C',
                margin=dict(l=20, r=20, t=40, b=20),
                height=200,
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='#1F2833', range=[-1.1, 1.1])
            )
            correlation_chart_placeholder.plotly_chart(fig_c, use_container_width=True, key=f"stream_corr_{tick['event_id']}")
            
            # Sleep throttling
            time.sleep(polling_speed)
