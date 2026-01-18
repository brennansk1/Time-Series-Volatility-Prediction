import pandas as pd
import json
import os

def save_metrics(metrics, name, path):
    os.makedirs(path, exist_ok=True)
    file = os.path.join(path, f"{name}_metrics.json")
    with open(file, 'w') as f:
        json.dump(metrics, f, indent=4)

def save_results_csv(df, name, path):
    os.makedirs(path, exist_ok=True)
    df.to_csv(os.path.join(path, f"{name}_predictions.csv"))

def save_comparison_table(metrics_list, path):
    # metrics_list: list of dicts with 'Model' key
    df = pd.DataFrame(metrics_list)
    os.makedirs(path, exist_ok=True)
    df.to_csv(os.path.join(path, "model_comparison.csv"), index=False)
