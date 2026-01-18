from autogluon.timeseries import TimeSeriesPredictor
import pandas as pd
import numpy as np
import shutil
import os
import torch

# Check GPU availability for AutoGluon
if torch.cuda.is_available():
    print(f"Using GPU for AutoGluon: {torch.cuda.get_device_name(0)}")
else:
    print("GPU not available for AutoGluon, using CPU")

class AutoGluonModel:
    def __init__(self, time_limit=60, savedir='autogluon_ts_model'):
        self.time_limit = time_limit
        self.savedir = savedir
        
        # Clean up old model if exists
        if os.path.exists(self.savedir):
             try:
                 shutil.rmtree(self.savedir)
             except:
                 pass

    def fit(self, returns):
        # returns is a Series with DatetimeIndex
        # Prepare DataFrame to Autogluon format
        
        # Reset index to get 'timestamp' column
        df = returns.to_frame(name='target')
        df['item_id'] = 'asset'
        df['target'] = df['target']**2 # Predict variance proxy
        
        # Dataframe needs to include index as column or be reset
        df = df.reset_index().rename(columns={returns.index.name or 'index' or 'Date': 'timestamp'})
        
        if 'timestamp' not in df.columns:
            # Fallback if rename failed or index had no name
             df['timestamp'] = pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq='B')

        # Pass freq='B' to handle stock data periodicity
        self.predictor = TimeSeriesPredictor(target='target', path=self.savedir, verbosity=0, freq='B')
        self.predictor.fit(df, time_limit=self.time_limit)

    def predict_next_volatility(self, returns):
        # returns needed for context
        df = returns.to_frame(name='target')
        df['item_id'] = 'asset'
        df['target'] = df['target']**2
        df = df.reset_index().rename(columns={returns.index.name or 'index' or 'Date': 'timestamp'})
        
        if 'timestamp' not in df.columns:
             df['timestamp'] = pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq='D')

        # Predict
        try:
            predictions = self.predictor.predict(df)
            # Check output structure
            if 'mean' in predictions.columns:
                 pred_var = predictions.loc['asset', 'mean'].iloc[0]
                 return np.sqrt(max(0, pred_var))
            else:
                 return np.nan
        except Exception as e:
            print(f"AutoGluon prediction failed: {e}")
            return np.nan
