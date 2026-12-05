import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.pyplot import xlabel, tight_layout

df = pd.read_csv("Data/Raw/Telco-Customer-Churn.csv")
# print(df.head(10))
print(df.shape)
print(df.columns)
print(df.dtypes)
print(df['Churn'].value_counts())
# print(df.isna().sum())
# print(df.duplicated())


df['TotalCharges']= pd.to_numeric(df['TotalCharges'], errors='coerce')
# print(df['TotalCharges'].dtypes)
# print(df['TotalCharges'].isna().sum())
df= df.dropna(subset=['TotalCharges']).copy()
# print(df.shape)
# print(df['TotalCharges'].isna().sum())

# checking the dataset after cleaning and EDA
print(df.shape)
# print(df.duplicated())
# print(df.isna().sum())

# Churn distributions:
print("\n Churn Distributions")
print(df['Churn'].value_counts())

print("\nChurn percentage:")
print(df['Churn'].value_counts(normalize=True).mul(100).round(2))

# Visualizing churn distributions:

sns.countplot(data=df, x='Churn')
plt.title("Overall Distribution of Customer who churned vs stayed")
plt.savefig('churn_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 1. Summary statistics

print(df[['tenure','MonthlyCharges', 'TotalCharges']].describe())

# creating numerical distributions using boxplot
num_col = ['tenure', 'MonthlyCharges', 'TotalCharges']

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, col in zip(axes, num_col):
    sns.boxplot(y=df[col], ax=ax)
    ax.set_title(f'Boxplot of {col}')

fig.suptitle('Numerical Distribution Analysis Using Boxplots', fontsize=16)
plt.tight_layout()
plt.savefig('numerical_distribution_boxplots.png', dpi=300, bbox_inches='tight')
plt.show()


for col in num_col:
    Q1= df[col].quantile(0.25)
    Q3= df[col].quantile(0.75)
    IQR= Q3-Q1

    lower= Q1-1.5*IQR
    upper= Q3 + 1.5*IQR

    outliers= df[(df[col]<lower) | (df[col]>upper)]
    print(f"\n{col}")
    print("Lower bound:", lower)
    print("Upper bound:", upper)
    print("Number of potential outliers:", len(outliers))


fig, axes= plt.subplots(1,3,figsize=(15,4))
for ax, col in zip(axes, num_col):
    sns.histplot(data=df, x=col, kde=True, ax=ax )
    ax.set_title(f'Distribution of {col}')
fig.suptitle('Numerical Distribution Analysis Using HistPlot', fontsize=16)
plt.tight_layout()
plt.savefig('numerical_distribution_histplot.png', dpi=300, bbox_inches='tight')
plt.show()


# Bivariable
print(
df.groupby('Churn')['tenure'].describe()
)

sns.boxplot(data=df, x='tenure', y='Churn')

plt.title('Customer Tenure by Churn Status')
plt.xlabel('Tenure')
plt.ylabel('Churn')
# plt.show()

# print(df.groupby('Churn')['MonthlyCharges'].describe())
# print(df.groupby('Churn')['TotalCharges'].describe())


# Analyzing categorical columns:
categorical_cols = [
    'Contract',
    'InternetService',
    'PaymentMethod',
    'TechSupport',
    'OnlineSecurity',
    'PaperlessBilling',
    'SeniorCitizen',
    'Partner'
]

# Calculate churn rates for all variables
fig, axes= plt.subplots(4,2, figsize=(15,20))
axes= axes.flatten()
for i, col in enumerate(categorical_cols):
    churn_rate= pd.crosstab(df[col], df['Churn'], normalize='index')*100

    print(f"\n churn rate, {col}:")
    print(churn_rate.round(2))

    sns.barplot(
        data=df,
        x=col,
        y=df['Churn'].eq('Yes').astype(int),
        estimator='mean',
        errorbar=None,
        ax=axes[i]
    )
plt.tight_layout()
# plt.show()

# Overall conclusion: Month-to-month contracts, electronic check payments, fiber optic service,
# and the absence of tech support or online security are associated with higher churn.
# These are associations, not proof of cause and effect.

# Create a correlation heatmap

num_corr= df[num_col].corr()
print(num_corr)

plt.figure(figsize=(8,4))
sns.heatmap(num_corr, annot=True, cmap='coolwarm', fmt='.2f',vmin=-1,vmax=1)
plt.title('Correlation Heatmap of Numerical Variables')
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

# Tenure and TotalCharges have the strongest relationship.
# This makes sense because total charges depend partly on how long a customer has been paying.

# compare Contract, Tenure, and Churn with a boxplot:

df['TenureGroup'] = pd.cut(
    df['tenure'],
    bins=[0, 12, 24, 48, 72],
    labels=['0-12', '13-24', '25-48', '49-72'],
    include_lowest=True
)

result = pd.crosstab(
    [df['Contract'], df['TenureGroup']],
    df['Churn'],
    normalize='index'
) * 100

# print(result.round(2))

# Month-to-month customers, especially those in their first year, have the highest churn rates.
# Two-year contract customers have the lowest churn rates across all tenure groups

#  Visualizing

plt.figure(figsize=(8,4))
sns.boxplot(data=df, x='Contract', y='tenure', hue='Churn')
plt.title('Customer Tenure by Contract Type and Churn')
plt.xlabel('Contract Type')
plt.ylabel('Tenure (Months)')
plt.tight_layout()
plt.savefig('customer_churn_by_contract_and_tenure.png',
            dpi=300, bbox_inches='tight')
plt.show()


# Compare InternetService, MonthlyCharges, and Churn

print(df.groupby(['InternetService', 'Churn'])['MonthlyCharges'].agg(
    ['count', 'mean', 'median']
).round(2))

# Conclusion: Churned customers do not necessarily pay higher monthly charges within each internet service group.
# However, fiber optic has the largest number of churned customers.

# Visualizing using Boxplot:
plt.figure(figsize=(8,4))
sns.boxplot(data=df, x='InternetService', y='MonthlyCharges', hue='Churn')
plt.title('Monthly Charges by Internet Service and Churn Status')
plt.xlabel('Internet Service Type')
plt.ylabel('Monthly Charges')
plt.tight_layout()
plt.savefig('monthly_charges_by_internet_service_and_churn.png',
            dpi=300, bbox_inches='tight')
plt.show()






