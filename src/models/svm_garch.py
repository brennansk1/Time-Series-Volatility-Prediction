from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd

class SVMGarchModel:
    def __init__(self, C=1.0, epsilon=0.1, lags=5):
        self.C = C
        self.epsilon = epsilon
        self.lags = lags
        self.model = SVR(kernel='rbf', C=C, epsilon=epsilon)
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler() # Optional, but good for SVR

    def _create_features(self, returns):
        # Create lag features of squared returns (proxy for volatility)
        df = pd.DataFrame({'returns': returns})
        df['sq_returns'] = df['returns']**2
        
        features = []
        for lag in range(1, self.lags + 1):
            col = f'lag_sq_{lag}'
            df[col] = df['sq_returns'].shift(lag)
            features.append(col)
            
        df = df.dropna()
        return df, features

    def fit(self, returns):
        """
        Fit SVR to predict squared returns based on lagged squared returns.
        Using squared returns as a noisy proxy for realized variance.
        """
        df, features = self._create_features(returns)
        if len(df) == 0:
            return

        X = df[features]
        y = df['sq_returns'].values.reshape(-1, 1)

        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y)
        
        self.model.fit(X_scaled, y_scaled.ravel())

    def predict_next_volatility(self, recent_returns):
        """
        Predict next step volatility given recent history.
        :param recent_returns: Series containing at least 'self.lags' returns.
        """
        df, features = self._create_features(recent_returns)
        if len(df) == 0:
            # Fallback if not enough data
            return np.nan
        
        # Take the last row of features (most recent lags)
        last_X = df[features].iloc[[-1]]
        last_X_scaled = self.scaler_X.transform(last_X)
        
        pred_scaled = self.model.predict(last_X_scaled)[0]
        # Inverse transform
        pred_sq = self.scaler_y.inverse_transform([[pred_scaled]])[0][0]
        
        # Ensure non-negative
        return np.sqrt(max(0, pred_sq))
