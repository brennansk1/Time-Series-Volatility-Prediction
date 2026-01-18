import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import StandardScaler
import os

# Suppress TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Configure GPU for Jetson Orin Nano
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"Using {len(gpus)} GPU(s) for TensorFlow")
    except RuntimeError as e:
        print(f"GPU configuration error: {e}")
else:
    print("No GPU detected, using CPU")

class NeuralNetModel:
    def __init__(self, units=50, epochs=20, batch_size=32, lags=5):
        self.units = units
        self.epochs = epochs
        self.batch_size = batch_size
        self.lags = lags
        self.model = None
        self.trt_model = None
        self.scaler = StandardScaler()

    def _create_sequences(self, returns):
        # Use returns and squared returns as features
        df = pd.DataFrame({'returns': returns, 'sq_returns': returns**2})
        data = df.values
        
        X, y = [], []
        for i in range(self.lags, len(data)):
            X.append(data[i-self.lags:i]) # Sequence of (returns, sq_returns)
            y.append(data[i, 1]) # Target: current sq_returns
            
        return np.array(X), np.array(y)

    def fit(self, returns):
        """
        Fit LSTM model.
        """
        X, y = self._create_sequences(returns)
        if len(X) == 0:
            return

        # Scaling
        # Shape: (samples, lags, features)
        samples, lags, feats = X.shape
        X_reshaped = X.reshape(-1, feats)
        
        self.scaler.fit(X_reshaped)
        X_scaled = self.scaler.transform(X_reshaped).reshape(samples, lags, feats)
        
        # Build Model
        self.model = Sequential()
        self.model.add(LSTM(self.units, input_shape=(lags, feats)))
        self.model.add(Dropout(0.2))
        self.model.add(Dense(1)) 
        
        self.model.compile(optimizer='adam', loss='mse')
        self.model.fit(X_scaled, y, epochs=self.epochs, batch_size=self.batch_size, verbose=0)

        # Convert to TensorRT for faster inference on Jetson
        try:
            import tempfile
            with tempfile.TemporaryDirectory() as tmpdir:
                model_path = os.path.join(tmpdir, 'model')
                self.model.save(model_path)
                converter = tf.experimental.tensorrt.Converter(input_saved_model_dir=model_path)
                converter.convert()
                trt_path = os.path.join(tmpdir, 'trt_model')
                converter.save(trt_path)
                self.trt_model = tf.saved_model.load(trt_path)
                print("TensorRT model loaded for inference")
        except Exception as e:
            print(f"TensorRT conversion failed: {e}, using original model")

    def predict_next_volatility(self, recent_returns):
        if len(recent_returns) < self.lags:
            return np.nan
            
        segment = recent_returns.iloc[-self.lags:]
        df = pd.DataFrame({'returns': segment, 'sq_returns': segment**2})
        vals = df.values
        
        # Scale
        vals_scaled = self.scaler.transform(vals)
        X_input = vals_scaled.reshape(1, self.lags, 2)

        if self.trt_model:
            # Use TensorRT optimized model
            infer = self.trt_model.signatures['serving_default']
            pred = infer(tf.constant(X_input, dtype=tf.float32))
            pred_sq = pred['dense'].numpy()[0][0]
        else:
            pred_sq = self.model.predict(X_input, verbose=0)[0][0]
        return np.sqrt(max(0, pred_sq))
