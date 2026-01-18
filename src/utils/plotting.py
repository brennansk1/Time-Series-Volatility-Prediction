import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_predictions(df, title="Volatility Prediction"):
    plt.figure(figsize=(12, 6))
    # Plot only a subset if too large
    plot_df = df.iloc[-500:] if len(df) > 500 else df
    
    plt.plot(plot_df.index, plot_df['actual_vol_proxy'], label='Actual (Abs Return)', alpha=0.3, color='gray')
    plt.plot(plot_df.index, plot_df['predicted_vol'], label='Predicted Volatility', alpha=0.8, color='blue')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    return plt

def plot_error_dist(df):
    plt.figure(figsize=(10, 6))
    df_clean = df.dropna()
    errors = df_clean['predicted_vol'] - df_clean['actual_vol_proxy']
    sns.histplot(errors, kde=True, bins=50)
    plt.title("Error Distribution")
    plt.tight_layout()
    return plt
    
def plot_model_comparison(metrics_df, metric='RMSE'):
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Model', y=metric, data=metrics_df)
    plt.title(f"Model Comparison - {metric}")
    plt.tight_layout()
    return plt
