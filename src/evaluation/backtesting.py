import pandas as pd
import numpy as np
from tqdm import tqdm

class Backtester:
    def __init__(self, model, data, window_size=252, refit_interval=22):
        """
        Backtester with rolling window.
        :param model: Model instance
        :param data: pandas Series of LOG RETURNS
        :param window_size: Training window size
        :param refit_interval: How often to retrain the model (in steps). 
                               Computing costs can be high for small intervals.
        """
        self.model = model
        self.data = data 
        self.window_size = window_size
        self.refit_interval = refit_interval

    def run(self):
        predictions = []
        actuals = []
        dates = []
        
        n = len(self.data)
        
        # Start predictions after the first window
        if n <= self.window_size:
            print("Not enough data for backtesting.")
            return pd.DataFrame()
            
        print(f"Backtesting {type(self.model).__name__}...")
        
        for i in tqdm(range(self.window_size, n)):
            # Define training window
            train_data = self.data.iloc[i-self.window_size:i]
            
            # Retrain?
            if (i - self.window_size) % self.refit_interval == 0:
                try:
                    self.model.fit(train_data)
                except Exception as e:
                    print(f"Fit failed at {self.data.index[i]}: {e}")
                    pass
            
            # Predict for time i (using information up to i-1 which is inside train_data)
            # Actually train_data includes i-1.
            # We are predicting volatility for step i.
            
            try:
                # Some models might need explicit 'recent_returns'
                if hasattr(self.model, 'predict_next_volatility'):
                     # Pass recent returns just in case model is stateless/needs it
                     pred_vol = self.model.predict_next_volatility(train_data)
                elif hasattr(self.model, 'predict'):
                     # Fallback
                     pred_vol = self.model.predict(train_data)
                else:
                     pred_vol = np.nan
                     
                predictions.append(pred_vol)
            except Exception as e:
                # print(f"Pred failed at {self.data.index[i]}: {e}")
                predictions.append(np.nan)
            
            # Actual: Absolute return as proxy for volatility?
            # Or if we have realized volatility pre-calculated, we should pass that column instead.
            # But here 'data' is passed as returns usually.
            # Let's use absolute return |r_t| as proxy to compare against.
            
            actual_proxy = np.abs(self.data.iloc[i])
            actuals.append(actual_proxy)
            dates.append(self.data.index[i])

        df = pd.DataFrame({
            'date': dates,
            'actual_vol_proxy': actuals,
            'predicted_vol': predictions
        }).set_index('date')
        
        return df
