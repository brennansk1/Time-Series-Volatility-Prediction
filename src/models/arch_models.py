from arch import arch_model
import numpy as np
import pandas as pd

class ArchModel:
    def __init__(self, p=1, q=1, model_type='GARCH', dist='Normal'):
        self.p = p
        self.q = q
        self.model_type = model_type
        self.dist = dist
        self.model = None
        self.res = None
        self.scale = 100.0 # Scaling helps optimization

    def fit(self, returns):
        """
        Fit the ARCH/GARCH model.
        :param returns: pandas Series of log returns.
        """
        # Rescale returns
        scaled_returns = returns * self.scale
        
        vol = 'GARCH'
        o = 0
        if self.model_type == 'ARCH':
            vol = 'ARCH'
        elif self.model_type == 'EGARCH':
            vol = 'EGARCH' # arch library supports EGARCH
        elif self.model_type == 'GJR-GARCH':
            vol = 'GARCH'
            o = 1 # One asymmetric lag
        
        # Define model
        self.model = arch_model(scaled_returns, vol=vol, p=self.p, o=o, q=self.q, dist=self.dist.lower())
        
        # Fit
        # disp='off' suppresses output
        self.res = self.model.fit(disp='off')
        
    def predict_next_volatility(self):
        """
        Predict one-step ahead volatility.
        :return: Standard deviation (volatility)
        """
        if self.res is None:
            raise Exception("Model not fitted")
        
        # horizon=1 forecast
        forecast = self.res.forecast(horizon=1)
        # Get variance of the last prediction (next step)
        next_var = forecast.variance.iloc[-1].values[0]
        
        # Convert to std dev and rescale back
        return np.sqrt(next_var) / self.scale

    def predict_horizon(self, horizon=5):
        if self.res is None:
            raise Exception("Model not fitted")
        forecast = self.res.forecast(horizon=horizon)
        # Variances
        vars = forecast.variance.iloc[-1].values
        return np.sqrt(vars) / self.scale
