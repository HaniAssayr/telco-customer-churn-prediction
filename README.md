# Customer Churn Analysis

## Project Overview
This project explores customer churn patterns to identify customer,
characteristics associated with leaving a telecommunications company.

## Objectives
- Explore customer demographics, services, contracts, and charges.
- Identify factors associated with customer churn.
- Prepare the dataset for churn prediction.

## Exploratory Data Analysis

### Key Findings
- Contract: Month-to-month customers have a churn rate of 42.71%, compared with 2.85% for two-year contracts.
- Tenure: Newer month-to-month customers have particularly high churn (51.35% among customers with 0–12 months of tenure).
- Internet Service: Fiber optic customers have a churn rate of 41.89%.
- Payment Method: Electronic check users have a churn rate of 45.29%.
- Additional Services: Customers without TechSupport or OnlineSecurity have higher churn rates.
- Correlation: Tenure and TotalCharges have a strong positive correlation (0.83).

### Visualizations:

#### Churn Distribution
churn_distribution.png

#### Numerical distributions using boxplot and histplot
numerical_distribution_boxplots.png
numerical_distribution_histplot.png

#### Correlation Heatmap
correlation_heatmap.png
#### Customer Churn by Contract and Tenure
customer_churn_by_contract_and_tenure.png

#### Monthly Charges by Internet Service and Churn
monthly_charges_by_internet_service_and_churn.png


## Model Development

Three classification models were compared:
- Logistic Regression
- Random Forest
- XGBoost
Logistic Regression was selected based on the initial model comparison and 
further optimized using cross-validation,hyperparameter tuning, and 
classification threshold evaluation.

### Final Model Performance

The selected Logistic Regression model achieved the following results on the test set:

Metric        Churn Class 
Precision      50% 
Recall         79% 
F1-score       61% 

**Overall accuracy:74%**

The model identifies approximately 79% of customers who churn. 
However, its 50% precision indicates that some customers flagged as potential churners will not actually leave.

### Threshold Optimization

Different classification thresholds were evaluated to understand the trade-off between precision and recall. 
A threshold of (0.50) achieved the highest F1-score among the tested thresholds, 
providing a balance between identifying churners and limiting false-positive predictions.

## Conclusion

This project explored customer churn patterns and developed a machine learning model to predict potential churn.
Logistic Regression was selected and optimized to identify at-risk customers, 
achieving 79% recall on the reported test evaluation.

The results demonstrate the potential of machine learning to support customer retention efforts while
highlighting the trade-off between detecting churners and generating false positives.

## Tools Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Jupyter Notebook
- Git and GitHub  
