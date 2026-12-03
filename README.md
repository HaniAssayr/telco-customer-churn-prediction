# Telco Customer Churn Prediction

## 1. Project Overview

This project analyzes customer churn in the telecommunications industry using the IBM Telco Customer Churn dataset. The goal is to understand customer behavior, identify factors associated with churn, and develop machine learning models that predict whether a customer is likely to leave the company.

## 2. Business Problem

Customer churn can reduce recurring revenue and increase the cost of acquiring replacement customers. Telecommunications companies need to understand why customers leave and identify those who may be at risk.

This project aims to use customer data to support data-driven retention strategies.

## 3. Project Objectives

- Explore customer characteristics and churn patterns.
- Identify factors associated with customer churn.
- Clean and prepare the data for machine learning.
- Build and evaluate classification models.
- Translate model results into actionable business recommendations.

## 4. Dataset

**Source:** [IBM Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d)

The dataset contains 7,043 customer records and 21 columns, including customer tenure, contract type, monthly charges, internet services, payment methods, and churn status.

**Target variable:** `Churn`

- `Yes`: The customer left the company.
- `No`: The customer remained with the company.

The dataset is a sample intended for analysis and educational use.

## 5. Project Structure

```text
BusinesPerformance/
├── data/
│   └── raw/
│       └── Telco-Customer-Churn.csv
├── notebooks/
├── src/
├── reports/
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 6. Tools and Technologies

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- PyCharm
- Git and GitHub

## 7. Methodology

1. Data loading and inspection
2. Data cleaning and preprocessing
3. Exploratory data analysis (EDA)
4. Feature engineering and preparation
5. Model training
6. Model evaluation
7. Business insights and recommendations

## 8. Evaluation

Models will be evaluated using appropriate classification metrics, including precision, recall, F1-score, and confusion matrix. ROC-AUC may also be used to assess how well the model distinguishes customers who churn from those who stay.

Because identifying customers at risk of leaving is the main business objective, recall for the churn class will be an important consideration.

## 9. Current Status

**In progress.** The project is being organized and prepared for exploratory data analysis and machine learning.

Results and business recommendations will be added after the analysis and model evaluation are completed.

## 10. How to Run

1. Clone this repository.
2. Set up a Python virtual environment.
3. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Ensure the dataset is available at `data/raw/Telco-Customer-Churn.csv`.
5. Run the main script:

   ```bash
   python main.py
   ```

## 11. Business Value

The intended outcome is to help telecommunications businesses identify customers at risk of churn and investigate potential retention strategies. Predictions should support business decisions rather than replace customer-service judgment.

## 12. Author

**Hani Assayr**

GitHub: [HaniAssayr](https://github.com/HaniAssayr)
