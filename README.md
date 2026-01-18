# Volatility Prediction Model Comparison

This project designs a comprehensive system to compare volatility prediction models, focusing on verifying if AutoGluon outperforms traditional and advanced approaches including ARCH, GARCH variants, SVM-based GARCH, Neural Networks, Bayesian methods, and MCMC.

## Structure

- `data/`: Contains raw and processed data.
- `src/`: Source code for data acquisition, preprocessing, models, evaluation, and orchestration.
- `notebooks/`: Jupyter notebooks for analysis.
- `reports/`: Generated results and plots.
- `tests/`: Unit tests.

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   Or using Conda:
   ```bash
   conda env create -f environment.yml
   conda activate volatility_env
   ```

2. **Run**:
   ```bash
   python src/main.py
   ```

## Configuration
Edit `config.yaml` to change parameters.
