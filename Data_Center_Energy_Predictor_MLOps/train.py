import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import os

def train_datacenter_model():
    # 1. Generate Synthetic Data for Data Center Server Racks
    print("🚀 Generating Synthetic Data Center Telemetry...")
    np.random.seed(42)
    n_samples = 1500
    
    # Feature 1: CPU Utilization Percentage (10% to 100%)
    cpu_utiliozation = np.random.uniform(10, 100, n_samples)
    
    # Feature 2: Memory Usage Percentage (20% to 95%)
    memory_usage = np.random.uniform(20, 95, n_samples)
    
    # Feature 3: Ambient Room Temperature (Celsius) (18C to 30C)
    ambient_temp = np.random.uniform(18, 30, n_samples)
    
    # Feature 4: Number of Active Connections (100 to 5000)
    active_connections = np.random.randint(100, 5000, n_samples)
    
    # Target: Energy Consumption (kW per hour)
    # The higher the usage and temperature, the higher the cooling/processing power
    energy_consumption = (
        (cpu_utiliozation * 2.5) + 
        (memory_usage * 1.2) + 
        (np.where(ambient_temp > 24, (ambient_temp - 24) * 8.5, 0)) + # High temp penalty
        (active_connections * 0.015) + 
        np.random.normal(0, 15, n_samples) # Noise
    )
    
    df = pd.DataFrame({
        'CPU_Utilization': cpu_utiliozation,
        'Memory_Usage': memory_usage,
        'Ambient_Temp': ambient_temp,
        'Active_Connections': active_connections,
        'Energy_Consumption_kW': energy_consumption
    })
    
    X = df.drop('Energy_Consumption_kW', axis=1)
    y = df['Energy_Consumption_kW']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"✅ Data Generated. Training set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
    
    # 2. MLflow Experiment Tracking
    print("📈 Starting MLflow Run...")
    
    # Ensure mlruns directory is created in the current working directory
    mlflow.set_tracking_uri(f"file://{os.path.abspath('mlruns')}")
    mlflow.set_experiment("DataCenter_Energy_Prediction")
    
    with mlflow.start_run():
        
        # Define and Train the Model
        params = {
            "n_estimators": 150,
            "max_depth": 10,
            "random_state": 42
        }
        
        model = RandomForestRegressor(**params)
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Log Hyperparameters
        mlflow.log_params(params)
        
        # Log Metrics
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("r2_score", r2)
        
        # Log Model Artifact
        mlflow.sklearn.log_model(model, "datacenter_energy_model")
        
        print(f"✅ Training Complete!")
        print(f"📊 Results - R2 Score: {r2:.4f} | MSE: {mse:.2f}")
        print("📁 Artifacts logged to MLflow successfully.")

if __name__ == "__main__":
    train_datacenter_model()
