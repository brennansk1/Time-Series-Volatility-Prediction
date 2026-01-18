import yfinance as yf
import pandas as pd
import os
import yaml

class DataAcquisition:
    def __init__(self, config_path="config.yaml"):
        # Load config from the project root. Assuming this script is run from project root.
        if not os.path.exists(config_path):
             # Try looking one level up if run from src or subdirs (robustness)
             if os.path.exists(os.path.join("..", config_path)):
                 config_path = os.path.join("..", config_path)
        
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        self.raw_path = self.config["data"]["raw_path"]
        os.makedirs(self.raw_path, exist_ok=True)

    def fetch_data(self):
        tickers = self.config["data"]["tickers"]
        start_date = self.config["data"]["start_date"]
        end_date = self.config["data"]["end_date"]
        
        for ticker in tickers:
            print(f"Fetching data for {ticker}...")
            # yfinance download, auto_adjust=True gives OHLC adjusted for splits/dividends
            data = yf.download(ticker, start=start_date, end=end_date)
            
            if data.empty:
                print(f"Warning: No data found for {ticker}")
                continue
                
            file_path = os.path.join(self.raw_path, f"{ticker}.csv")
            data.to_csv(file_path)
            print(f"Saved to {file_path}")

if __name__ == "__main__":
    da = DataAcquisition()
    da.fetch_data()
