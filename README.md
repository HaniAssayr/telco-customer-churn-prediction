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

## Conclusion
The analysis identifies contract type, tenure, internet service, payment method, and additional 
services as variables associated with customer churn. 
These patterns can guide further investigation and customer-retention strategies.

## Next Steps
- Prepare and encode the data.
- Split the data into training and testing sets.
- Train a classification model.
- Evaluate predictive performance and identify useful retention insights.

## Tools Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Jupyter Notebook
- Git and GitHub
