# Dockerfile for Time Series Volatility Prediction on Jetson Orin Nano

FROM nvcr.io/nvidia/l4t-pytorch:r35.1.0-pth1.13-py3

# Set working directory
WORKDIR /app

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY config.yaml .
COPY environment.yml .

# Copy data if needed, but for now assume mounted
# VOLUME ["/app/data", "/app/reports"]

# Expose any ports if needed (none for this app)

# Default command
CMD ["python3", "src/main.py"]