# ⚡ DataCenterAI: Energy Consumption Predictor

> **An MLOps project demonstrating continuous prediction modeling, experiment tracking, and interactive dashboards for data center infrastructure.**

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Container-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

## 🌟 Project Overview

**DataCenterAI** is an application predicting the real-time energy consumption (kW) of server racks based on real-time operational metrics like CPU utilization and ambient temperature.

It implements a complete MLOps lifecycle:
1.  **Synthetic Data Generation:** Mimicking real-world IT loads inside `train.py`.
2.  **Experiment Tracking:** Uses **MLflow** for rigorous tracking of Hyperparameters, MSE, and R-Squared values.
3.  **App Deployment:** Implements a premium **Streamlit** dashboard for monitoring and interactive inferences.
4.  **Containerization:** Fully packaged via **Docker** for production readiness.

## 📊 MLOps Pipeline Structure

| Component | Responsibility |
| :--- | :--- |
| **`train.py`** | Handles synthetic data generation, trains an `XGBRegressor`, and logs metrics/artifacts to MLflow. |
| **`app.py`** | Serves the loaded MLflow model via a high-performance Streamlit UI. |
| **`Dockerfile`** | Packages the entire environment into a lightweight image. |

## ⚙️ How to Run Locally

### 1. Setup Environment
```bash
pip install -r requirements.txt
```

### 2. Train the Model
This will generate the synthetic data, run the XGBoost training loop, and register the metrics with MLflow.
```bash
python train.py
```

### 3. Launch the Dashboard
```bash
streamlit run app.py
```

## 🐳 Docker Deployment
```bash
docker build -t datacenter-ai-mlops .
docker run -p 8080:8080 datacenter-ai-mlops
```
