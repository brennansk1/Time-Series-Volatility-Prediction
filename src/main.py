import argparse
import yaml
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import datetime
import warnings
import torch

# Suppress harmless warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Ensure src is in path if run directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_acquisition import DataAcquisition
from src.preprocessing import Preprocessing
from src.evaluation.backtesting import Backtester
from src.evaluation.metrics import calculate_metrics
from src.utils.plotting import plot_predictions, plot_error_dist, plot_model_comparison
from src.utils.reporting import save_metrics, save_results_csv, save_comparison_table

from src.models.arch_models import ArchModel
from src.models.svm_garch import SVMGarchModel
from src.models.neural_net import NeuralNetModel
from src.models.bayesian_mcmc import BayesianModel
from src.models.autogluon_model import AutoGluonModel

def load_config(path="config.yaml"):
    if not os.path.exists(path):
         if os.path.exists(os.path.join("..", path)):
             path = os.path.join("..", path)
    with open(path, "r") as f:
        return yaml.safe_load(f)

def log(msg):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}")

def main():
    parser = argparse.ArgumentParser(description="Volatility Prediction Pipeline")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--skip-data", action="store_true", help="Skip data fetching and processing")
    parser.add_argument("--test-mode", action="store_true", help="Run with reduced parameters for testing")
    parser.add_argument("--model", type=str, help="Run only a specific model (e.g., 'AutoGluon', 'LSTM')")
    args = parser.parse_args()

    config = load_config(args.config)

    # Log GPU information
    if torch.cuda.is_available():
        log(f"GPU available: {torch.cuda.get_device_name(0)}")
        log(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        log("No GPU available")

    # 1. Data & Preprocessing
    if not args.skip_data:
        log("Starting Data Acquisition...")
        da = DataAcquisition(args.config)
        da.fetch_data()
        
        log("Starting Preprocessing...")
        pp = Preprocessing(args.config)
        pp.process_all()
    
    # 2. Iterate Tickers
    tickers = config["data"]["tickers"]
    processed_path = config["data"]["processed_path"]
    results_path = config["output"]["results_path"]
    
    if args.test_mode:
        tickers = tickers[:1]
        log(f"Test mode enabled: Processing only {tickers[0]}")
    
    global_metrics_list = []

    for ticker_idx, ticker in enumerate(tickers):
        log(f"--- Processing Ticker {ticker_idx + 1}/{len(tickers)}: {ticker} ---")
        file_path = os.path.join(processed_path, f"{ticker}_processed.csv")
        if not os.path.exists(file_path):
            log(f"Data not found for {ticker}, skipping.")
            continue
            
        df = pd.read_csv(file_path, index_col=0, parse_dates=True)
        returns = df['log_returns']
        
        # Instantiate Models
        all_models = {}
        
        # GARCH
        garch_cfg = config["models"]["garch"]
        all_models['GARCH'] = ArchModel(p=garch_cfg['p'], q=garch_cfg['q'], model_type='GARCH')
        all_models['GJR-GARCH'] = ArchModel(p=garch_cfg['p'], q=garch_cfg['q'], model_type='GJR-GARCH')
        
        # SVM
        svm_cfg = config["models"]["svm"]
        all_models['SVM-GARCH'] = SVMGarchModel(C=svm_cfg['C'], epsilon=svm_cfg['epsilon'])
        
        # LSTM
        lstm_cfg = config["models"]["lstm"]
        epochs = 1 if args.test_mode else lstm_cfg['epochs']
        all_models['LSTM'] = NeuralNetModel(units=lstm_cfg['units'], epochs=epochs, batch_size=lstm_cfg['batch_size'])
        
        # Bayesian
        # Drastically reduce samples in test mode for basic functional verification
        bayes_samples = 20 if args.test_mode else 500
        all_models['Bayesian-SV'] = BayesianModel(samples=bayes_samples, tune=10 if args.test_mode else bayes_samples//2)
        
        # AutoGluon
        time_limit = 10 if args.test_mode else config["models"]["autogluon"]["time_limit"]
        all_models['AutoGluon'] = AutoGluonModel(time_limit=time_limit, savedir=f"autogluon_{ticker}")

        # Filter models if arg provided
        if args.model:
            models = {k: v for k, v in all_models.items() if args.model.lower() in k.lower()}
            if not models:
                log(f"No models matched '{args.model}'. Available: {list(all_models.keys())}")
        else:
            models = all_models

        ticker_metrics_list = []
        
        for name, model in models.items():
            log(f"Running model: {name}")
            # Backtest
            refit = 200 
            if args.test_mode:
                refit = 10000 
                
            backtester = Backtester(model, returns, window_size=252, refit_interval=refit)
            results = backtester.run()
            
            if results.empty:
                log(f"Skipping {name} due to empty results")
                continue
                
            # Calc metrics
            metrics = calculate_metrics(results['actual_vol_proxy'], results['predicted_vol'])
            metrics['Model'] = name
            metrics['Ticker'] = ticker
            ticker_metrics_list.append(metrics)
            global_metrics_list.append(metrics)
            
            log(f"Finished {name}. Metrics: {metrics}")
            
            # Save
            ticker_res_path = os.path.join(results_path, ticker)
            save_results_csv(results, name, ticker_res_path)
            save_metrics(metrics, name, ticker_res_path)
            
            # Plot
            try:
                p = plot_predictions(results, title=f"{ticker} - {name} Volatility")
                p.savefig(os.path.join(ticker_res_path, f"{name}_pred_plot.png"))
                p.close()
            except Exception as e:
                log(f"Plotting failed for {name}: {e}")
            
        # Summary for Ticker
        if ticker_metrics_list:
            ticker_res_path = os.path.join(results_path, ticker)
            save_comparison_table(ticker_metrics_list, ticker_res_path)
            comp_df = pd.DataFrame(ticker_metrics_list)
            try:
                p = plot_model_comparison(comp_df, metric='RMSE')
                p.savefig(os.path.join(ticker_res_path, "model_comparison_rmse.png"))
                p.close()
            except Exception as e:
                 log(f"Comparison plot failed: {e}")

    # Global Summary
    if global_metrics_list:
        log("Saving global model comparison...")
        global_df = pd.DataFrame(global_metrics_list)
        global_file = os.path.join(results_path, "global_model_comparison.csv")
        global_df.to_csv(global_file, index=False)
        log(f"Global results saved to {global_file}")
    else:
        log("No results generated.")

if __name__ == "__main__":
    main()
