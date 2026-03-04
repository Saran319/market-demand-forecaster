# 📦 Self-Learning Market Demand Forecaster

> **Time-series demand forecasting model achieving ~85% prediction accuracy across 10 product categories, integrated with a Power BI dashboard for inventory planning and pricing decisions**

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4-F7931E?logo=scikit-learn) ![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-F2C811?logo=powerbi) ![Accuracy](https://img.shields.io/badge/Accuracy-~85%25-brightgreen)

---

## 📌 Project Overview

A machine learning forecasting system that learns historical demand patterns and generates 6-month ahead predictions per product category. Forecasts are automatically exported to a Power BI dashboard used by supply chain and pricing teams.

| Dimension | Detail |
|---|---|
| **Categories** | 10 product categories |
| **Forecast Horizon** | 6 months ahead |
| **Model Accuracy** | ~85% (MAPE-based) |
| **Validation** | TimeSeriesSplit (5-fold) |
| **Output** | CSV → Power BI automated refresh |

---

## 🤖 Models Compared

| Model | Accuracy | Notes |
|-------|----------|-------|
| **Gradient Boosting** ✅ | ~85% | Best performer; handles non-linearity well |
| Random Forest | ~83% | Robust; less prone to overfitting |
| Ridge Regression | ~78% | Fast baseline; struggles with seasonality |

> **Winner:** Gradient Boosting Regressor with `TimeSeriesSplit` cross-validation

---

## 🧠 Feature Engineering

The model uses **16 input features** derived from raw demand history:

| Feature Group | Features |
|---|---|
| **Lag Features** | Demand at t-1, t-2, t-3, t-6, t-12 |
| **Rolling Stats** | 3-month & 6-month mean + std deviation |
| **Calendar** | Month, quarter, is_year_end, is_summer |
| **Trend** | Linear month index |
| **Categorical** | Encoded product category |
| **Promotion** | Binary flag for promotional months |

---

## 📊 Results

```
Category          | 6-Month Forecast | MoM Growth
------------------|-----------------|------------
Electronics       |     47,230 units |     +4.2%
Clothing          |     31,890 units |     +2.8%
Food & Beverage   |     62,100 units |     +1.5%
Sports            |     18,750 units |     +6.1%  ← High growth
  ...
```

---

## 🗂️ Repository Structure

```
market-demand-forecaster/
├── data/
│   └── demand_data.csv           # 36-month historical demand (10 categories)
├── notebooks/
│   ├── 01_EDA.ipynb              # Time series EDA & decomposition
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_evaluation.ipynb # Model comparison & backtesting
├── src/
│   └── forecaster.py             # Full ML pipeline
├── models/
│   └── demand_forecaster.pkl     # Serialised trained model
├── dashboards/
│   └── demand_forecast.pbix      # Power BI dashboard
├── reports/
│   ├── forecasts.csv             # 6-month forecast output (Power BI input)
│   ├── forecast_Electronics.png
│   ├── forecast_Clothing.png
│   └── category_forecast_comparison.png
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Usage

```bash
# 1. Clone the repository
git clone https://github.com/lakshithsaran/market-demand-forecaster.git
cd market-demand-forecaster

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train model & generate forecasts
python src/forecaster.py

# 4. Explore analysis notebooks
jupyter notebook notebooks/03_model_evaluation.ipynb
```

---

## 🖥️ Power BI Dashboard

The dashboard auto-refreshes from `reports/forecasts.csv`.

**Dashboard pages:**
1. **Forecast Overview** — 6-month demand outlook per category
2. **Historical vs. Forecast** — Actual vs. predicted line chart with CI bands
3. **Category Ranking** — Top categories by forecasted volume
4. **Inventory Planner** — Reorder point calculator based on forecast
5. **Model Performance** — Accuracy metrics and backtesting results

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python (Pandas, NumPy) | Data wrangling & feature engineering |
| Scikit-learn | ML models, TimeSeriesSplit, evaluation |
| Matplotlib | Forecast visualisation |
| Power BI | Interactive dashboard |
| Jupyter Notebook | EDA & model documentation |

---

## 👤 Author

**Lakshithsaran Balakumar Tamilarasi**  
MSc Data Science & Analytics — EPITA, Paris  
📧 lakshith7125@gmail.com | [LinkedIn](#) | [GitHub](#)
