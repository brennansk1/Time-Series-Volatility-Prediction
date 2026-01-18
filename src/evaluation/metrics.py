import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def calculate_metrics(y_true, y_pred):
    """
    Calculate MSE, MAE, RMSE.
    :param y_true: array-like of actual values
    :param y_pred: array-like of predicted values
    """
    # handle NaNs
    mask = ~np.isnan(y_pred) & ~np.isnan(y_true)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return {'MSE': np.nan, 'MAE': np.nan, 'RMSE': np.nan}
        
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    
    return {
        'MSE': mse,
        'MAE': mae,
        'RMSE': rmse
    }
