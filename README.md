# 📈 SALES FORECASTING AND ANALYTICS SYSTEM

An end-to-end Machine Learning project that forecasts weekly Walmart store sales using **Facebook Prophet** and **XGBoost**. The project follows a complete data science workflow - from exploratory data analysis and feature engineering to model comparison, REST API development, and an interactive Streamlit dashboard.

The objective is to help retail businesses anticipate future sales trends, support inventory planning, and enable data-driven business decisions.

---

## 📌 Project Overview

Retail businesses rely on accurate sales forecasting to optimize inventory, staffing, promotions, and supply chain operations. This project develops a forecasting system using historical Walmart sales data and compares two forecasting approaches:

- **Prophet** (Time Series Forecasting)
- **XGBoost** (Machine Learning Regression)

After evaluating both models using standard regression metrics, **Prophet was selected as the final production model** due to its superior forecasting performance.

---

## 🎯 Objectives

- Analyze historical weekly sales trends
- Identify seasonality and business patterns
- Forecast future weekly sales
- Compare traditional time-series forecasting with machine learning
- Deploy the forecasting model using FastAPI
- Visualize predictions using Streamlit

---

## 📂 Dataset

**Dataset:** Walmart Store Sales Forecasting Dataset

### Dataset Features

| Feature | Description |
|----------|-------------|
| Store | Store ID |
| Date | Weekly sales date |
| Weekly_Sales | Weekly sales amount (Target Variable) |
| Holiday_Flag | Indicates whether the week includes a major holiday |
| Temperature | Average weekly temperature |
| Fuel_Price | Weekly fuel price |
| CPI | Consumer Price Index |
| Unemployment | Unemployment rate |

Dataset Size

- **6,435 Records**
- **45 Stores**
- **8 Features**

---

# 🛠 Tech Stack

### Programming

- Python

### Data Analysis

- Pandas
- NumPy

### Visualization

- Matplotlib
- Plotly

### Machine Learning

- Prophet
- XGBoost
- Scikit-learn

### Deployment

- FastAPI
- Streamlit

### Model Persistence

- Joblib

---

# 📊 Exploratory Data Analysis

The following analyses were performed before model development:

- Historical Weekly Sales Trend
- Monthly Sales Analysis
- Holiday vs Non-Holiday Sales
- Store-wise Sales Comparison
- Correlation Analysis
- Sales Distribution
- Feature Importance Analysis

---

## 📸 EDA Screenshots

### Historical Sales Trend

![Historical Sales](images/historical_sales.png)

---

### Prophet Forecast

![Forecast](images/Prophet%20forecast.png)

---

### Prophet Components

![Components](images/Prophet%20Components.png)

---


# 🤖 Models Used

## 1. Prophet

Purpose

- Capture trend
- Model yearly seasonality
- Generate confidence intervals
- Forecast future weekly sales

Advantages

- Excellent for small time-series datasets
- Minimal feature engineering
- Handles seasonality automatically

---

## 2. XGBoost

Purpose

- Learn relationships using engineered features
- Compare ML performance with Prophet

Features Used

- Time Features
- Lag Features
- Rolling Mean Features
- Economic Indicators

---

# 📈 Model Performance

| Model | MAE | RMSE | MAPE |
|------|---------:|----------:|------:|
| Prophet | **63,118.34** | **79,028.16** | **4.03%** |
| XGBoost | 83,266.99 | 100,621.88 | 5.41% |

### Conclusion

Prophet consistently outperformed XGBoost across all evaluation metrics and was selected as the production forecasting model.

---

# 📊 Dashboard

The Streamlit dashboard provides:

- KPI Cards
- Historical Sales Visualization
- Future Sales Forecast
- Confidence Interval Visualization
- Model Comparison
- Forecast Table

### Dashboard

![Dashboard](images/Dashboard%20Overview.png)

---

# 🚀 FastAPI

The project includes a REST API for serving forecasting results.

## Available Endpoints

| Endpoint | Description |
|-----------|-------------|
| `/` | API Status |
| `/forecast` | Returns future sales forecast |
| `/metrics` | Returns model performance metrics |
| `/health` | Health Check |

### Swagger Documentation

![Swagger](images/Api%20Docs.png)

---

# 📁 Project Structure

```
sales-forecasting-system/

│
├── api/
│   └── app.py
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── images/
│
├── models/
│   ├── prophet_store1.pkl
│   ├── forecast.csv
│   └── metrics.json
│
├── notebooks/
│   └── Sales_Forecasting_Project.ipynb
│
├── src/
│   ├── train.py
│   └── predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# ⚡ Installation

## Clone Repository

```bash
git clone https://github.com/<your-username>/Sales-Forecasting-System.git

cd Sales-Forecasting-System
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run FastAPI

```bash
cd api

uvicorn app:app --reload
```

API Documentation

```
http://127.0.0.1:8000/docs
```

---

## Run Dashboard

```bash
cd dashboard

streamlit run app.py
```

---

# 💡 Business Insights

- Weekly sales exhibit recurring seasonal peaks, especially during holiday periods.
- Prophet effectively captured long-term sales trends and seasonality, outperforming the machine learning baseline.
- Economic variables such as Fuel Price, CPI, and Unemployment showed relatively weak correlations with weekly sales in this dataset.
- Accurate forecasting can support inventory planning, workforce scheduling, and promotional campaign planning.

---
