FROM python:3.11-slim

WORKDIR /app

# Copy and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy model (already in api/ directory)
COPY plant_disease_model.keras .

# Copy application code
COPY mainv2.py main.py

# Environment variables
ENV PORT=8080
ENV MODEL_PATH=./plant_disease_model.keras

# Expose port
EXPOSE 8080

# Start command
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
