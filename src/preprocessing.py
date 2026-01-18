import pandas as pd
import numpy as np
import os
import yaml

class Preprocessing:
    def __init__(self, config_path="config.yaml"):
        if not os.path.exists(config_path):
             if os.path.exists(os.path.join("..", config_path)):
                 config_path = os.path.join("..", config_path)
                 
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        self.raw_path = self.config["data"]["raw_path"]
        self.processed_path = self.config["data"]["processed_path"]
        self.window_size = self.config["preprocessing"]["window_size"]
        os.makedirs(self.processed_path, exist_ok=True)

    def calculate_log_returns(self, prices):
        return np.log(prices / prices.shift(1))

    def calculate_realized_volatility(self, returns):
        # Rolling standard deviation annualized
        # Assuming daily returns, annualized by sqrt(252)
        return returns.rolling(window=self.window_size).std() * np.sqrt(252)

    def process_all(self):
        tickers = self.config["data"]["tickers"]
        for ticker in tickers:
            print(f"Processing {ticker}...")
            raw_file = os.path.join(self.raw_path, f"{ticker}.csv")
            if not os.path.exists(raw_file):
                print(f"File not found: {raw_file}")
                continue
            
            # yfinance creates a header
            try:
                df = pd.read_csv(raw_file, index_col=0, parse_dates=True)
                
                # Clean up potential multi-index headers saved as rows
                # Force convert to numeric, turning strings (like 'Ticker', 'Price') into NaN
                for col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                
                # Drop rows that are now all NaN (like the extra header rows)
                df = df.dropna()
            except Exception as e:
                print(f"Error reading {raw_file}: {e}")
                continue

            prices = None
            if 'Adj Close' in df.columns:
                prices = df['Adj Close']
            elif 'Close' in df.columns:
                prices = df['Close']
            else:
                # If MultiIndex columns (e.g. Price, Ticker), it might be flattened incorrectly in CSV or stored with multiline header
                # Simplistic fallback:
                if len(df.columns) > 0:
                     prices = df.iloc[:, 0] # Take first column if uncertain
            
            if prices is None:
                print(f"Could not find price column for {ticker}")
                continue

            returns = self.calculate_log_returns(prices)
            volatility = self.calculate_realized_volatility(returns)
            
            # Combine into a clean DataFrame
            clean_df = pd.DataFrame({
                'price': prices,
                'log_returns': returns,
                'realized_volatility': volatility
            })
            
            # Forward fill then drop remaining NaNs
            clean_df = clean_df.ffill().dropna()
            
            out_file = os.path.join(self.processed_path, f"{ticker}_processed.csv")
            clean_df.to_csv(out_file)
            print(f"Saved processed data to {out_file}")

if __name__ == "__main__":
    pp = Preprocessing()
    pp.process_all()
