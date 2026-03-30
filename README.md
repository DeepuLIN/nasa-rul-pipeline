# 🚀 NASA CMAPSS - RUL Prediction

Predicting Remaining Useful Life (RUL) of aircraft engines using the NASA CMAPSS dataset.

---

## 🧠 Problem

Aircraft engines degrade over time. Predicting **Remaining Useful Life (RUL)** helps enable **predictive maintenance**, reducing downtime and cost.

---

## 📊 Dataset

NASA CMAPSS (Turbofan Engine Degradation Simulation)

- Multivariate time-series data
- Multiple engines (units)
- Run-to-failure trajectories

---

## ⚙️ Pipeline

1. Data Loading  
2. Preprocessing (RUL + sensor selection)  
3. Feature Engineering (rolling mean, std, diff)  
4. Sequence Modeling  
5. Model Training  
6. Evaluation  

---

## 🤖 Models

- XGBoost (baseline)
- CNN (sequence learning)
- Hybrid (CNN embeddings + XGBoost)
- Optuna (hyperparameter tuning)

---

## 📈 Results

| Model         | R2     | MAE   | RMSE  |
|--------------|--------|------|------|
| XGBoost      | 0.84   | 12.48 | 17.42 |
| XGB + Optuna | 0.84   | 12.41 | 17.41 |
| CNN          | ❌ Failed | — | — |
| Hybrid       | 0.71   | 17.11 | 23.23 |

---

## 🔍 Key Insights

- Feature engineering + XGBoost performed best  
- CNN struggled to learn temporal patterns  
- Hybrid performance depends heavily on embedding quality  
- Hyperparameter tuning provided marginal improvement  

---

## 🛠️ Tech Stack

- Python  
- PyTorch  
- XGBoost  
- Optuna  
- Scikit-learn  
- Pandas / NumPy  

---

## 📂 Project Structure

