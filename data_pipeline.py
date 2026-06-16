import os
import time
import logging
import numpy as np
import pandas as pd
import yfinance as yf

# Configure logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class DataHarvester:
    """Automated data-harvesting pipeline with retries, validation checks, and structured storage."""
    
    def __init__(self, storage_dir: str = "project_dataset"):
        self.storage_dir = storage_dir
        # Ensure local storage directory exists
        os.makedirs(self.storage_dir, exist_ok=True)
        logger.info(f"Initialized local storage directory: {self.storage_dir}/")

    def harvest_ticker(self, ticker: str, start_date: str, end_date: str, max_retries: int = 3, backoff_factor: float = 2.0) -> str:
        """Downloads historical price matrix from API with retry mechanics and error checking."""
        df = None
        delay = 1.0
        
        for attempt in range(1, max_retries + 1):
            try:
                logger.info(f"Downloading matrix for {ticker} (Attempt {attempt}/{max_retries})...")
                df = yf.download(ticker, start=start_date, end=end_date, interval="1d", auto_adjust=True)
                
                # Check for empty dataframe returns
                if df is None or df.empty:
                    raise ValueError(f"Empty dataframe returned for {ticker}")
                
                logger.info(f"Successfully retrieved raw data matrix for {ticker}. Shape: {df.shape}")
                break
                
            except Exception as e:
                logger.warning(f"Download attempt {attempt} failed: {str(e)}")
                if attempt == max_retries:
                    raise ConnectionError(f"API connectivity failed after {max_retries} attempts for {ticker}.")
                
                # Exponential backoff sleep
                time.sleep(delay)
                delay *= backoff_factor

        # Standardize multi-level columns if present
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
        
        # Ingestion data validation & cleaning layer
        df_cleaned = self.validate_and_clean_matrix(df, ticker)
        
        # Save output structured file to disk
        file_path = os.path.join(self.storage_dir, f"{ticker}_raw.csv")
        df_cleaned.to_csv(file_path)
        logger.info(f"Cleaned dataset saved successfully to: {file_path}")
        return file_path

    def validate_and_clean_matrix(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Executes structural checks, drops duplicates, interpolates null segments, and validates pricing bounds."""
        df = df.copy()
        
        # Check index type
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df.index.name = "Date"
        
        # 1. Structural integrity check: Close price is required
        if "Close" not in df.columns:
            raise ValueError(f"Structural Parsing Failure: Close price series missing in {ticker} download.")
            
        # 2. Duplicate entries cleaning
        duplicates = df.index.duplicated().sum()
        if duplicates > 0:
            logger.warning(f"Dropped {duplicates} duplicate datetime indices for {ticker}.")
            df = df[~df.index.duplicated(keep='first')]

        # 3. Clean missing or null blocks using linear chronological interpolation
        null_counts = df.isnull().sum().sum()
        if null_counts > 0:
            logger.warning(f"Detected {null_counts} null values in {ticker} matrices. Applying linear interpolation.")
            df = df.interpolate(method="linear").ffill().bfill()
            
        # 4. Data-validation rules: Pricing bounds must be positive, Volume non-negative
        invalid_prices = (df['Close'] <= 0).sum()
        if invalid_prices > 0:
            logger.error(f"Data Validation Error: Found {invalid_prices} negative or zero prices in {ticker} close series.")
            # Drop zero or negative close price rows
            df = df[df['Close'] > 0]
            
        if "Volume" in df.columns:
            invalid_volume = (df['Volume'] < 0).sum()
            if invalid_volume > 0:
                logger.warning(f"Data Validation Warning: Found {invalid_volume} negative volumes. Resetting to 0.")
                df['Volume'] = df['Volume'].clip(lower=0)

        logger.info(f"Completed validation rules checking. Final clean shape: {df.shape}")
        return df

if __name__ == "__main__":
    # Test script execution harvesting data for SPY
    harvester = DataHarvester()
    try:
        harvester.harvest_ticker("SPY", "2023-01-01", "2025-06-01")
    except Exception as ex:
        logger.error(f"Pipeline Execution Failed: {str(ex)}")
