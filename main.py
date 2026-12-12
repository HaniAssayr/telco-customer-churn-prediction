import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn import preprocessing
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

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
# plt.show()

# 1. Summary statistics

print(df[['tenure','MonthlyCharges', 'TotalCharges']].describe())

# creating numerical distributions using boxplot
num_cols= ['tenure', 'MonthlyCharges', 'TotalCharges']

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, col in zip(axes, num_cols):
    sns.boxplot(y=df[col], ax=ax)
    ax.set_title(f'Boxplot of {col}')

fig.suptitle('Numerical Distribution Analysis Using Boxplots', fontsize=16)
plt.tight_layout()
plt.savefig('numerical_distribution_boxplots.png', dpi=300, bbox_inches='tight')
# plt.show()


for col in num_cols:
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
for ax, col in zip(axes, num_cols):
    sns.histplot(data=df, x=col, kde=True, ax=ax )
    ax.set_title(f'Distribution of {col}')
fig.suptitle('Numerical Distribution Analysis Using HistPlot', fontsize=16)
plt.tight_layout()
# plt.savefig('numerical_distribution_histplot.png', dpi=300, bbox_inches='tight')
# plt.show()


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
cat_cols = [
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
for i, col in enumerate(cat_cols):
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

num_corr= df[num_cols].corr()
print(num_corr)

plt.figure(figsize=(8,4))
sns.heatmap(num_corr, annot=True, cmap='coolwarm', fmt='.2f',vmin=-1,vmax=1)
plt.title('Correlation Heatmap of Numerical Variables')
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
# plt.show()

# Tenure and TotalCharges have the strongest relationship.
# This makes sense because total charges depend partly on how long a customer has been paying.

# compare Contract, Tenure, and Churn with a boxplot:

# df['TenureGroup'] = pd.cut(
#     df['tenure'],
#     bins=[0, 12, 24, 48, 72],
#     labels=['0-12', '13-24', '25-48', '49-72'],
#     include_lowest=True
# )
#
# result = pd.crosstab(
#     [df['Contract'], df['TenureGroup']],
#     df['Churn'],
#     normalize='index'
# ) * 100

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
# plt.show()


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
# plt.show()

# finalizing data quality and Data preparation;
# print(df.isna().sum())
# print(df.duplicated().sum())
# print(df.dtypes)
# print(df.describe())
# for col in df.select_dtypes(include='object').columns:
#     print(col, df[col].unique())

# Feature engineering

df['TenureGroup'] = pd.cut(df['tenure'],
                           bins=[-1,12, 24, 48,72],
                           labels=['New', 'Median', 'long', 'loyal'])
print(df['TenureGroup'])

print(df.groupby('TenureGroup', observed=True)['Churn'].value_counts(
    normalize=True).unstack().round(2)
)

# Visualizing tenuregroup and churn rate
sns.countplot(data=df, x='TenureGroup', hue='Churn')
plt.title('Customer churning by Tenure Group')
# plt.show()

# count subscription services
services = [
    'PhoneService', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport',
    'StreamingTV', 'StreamingMovies'
]

df['ServiceCount'] = (df[services] == 'Yes').sum(axis=1)

# print(df[['ServiceCount', 'Churn']].head())
# print(df.groupby('ServiceCount', observed=True)['Churn']
#       .apply(lambda x: (x == 'Yes').mean()).round(2))


# Split train and test
X= df.drop(columns=(['Churn', 'customerID']))
Y= df['Churn'].map({"Yes": 1, "No": 0})


X_train, X_test, Y_train, Y_test = train_test_split(
    X,Y,
    test_size=0.2,
    stratify=Y,
    random_state=42 )

# Identifying numerical and categorical column:
num_col= X_train.select_dtypes(include='number').columns
cat_col= X_train.select_dtypes(include=['str','object', 'bool','category']).columns

# Building a leakage-safe preprocessing pipeline
num_pipe= Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
cat_pipe= Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder' ,OneHotEncoder(handle_unknown='ignore'))
])

preprocessor= ColumnTransformer([
    ('num', num_pipe,num_col),
    ('cat', cat_pipe, cat_col)
])

LR_model= Pipeline([
    ('preprocessor', preprocessor),
    ('model', LogisticRegression(max_iter=1000,
                                class_weight='balanced'))
])

LR_model.fit(X_train, Y_train)
LR_pred= LR_model.predict(X_test)

# print(f"Classification report:",classification_report(Y_test, LR_pred))
# print(f"Accuracy score: ",accuracy_score(Y_test, LR_pred)*100 )
# print(f"Confusion matrix:", confusion_matrix(Y_test, LR_pred))

# Validating stratified 5fold cross validation:
cv= StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scores= cross_val_score(
    LR_model, X_train, Y_train, cv=cv,
    scoring='f1', n_jobs=-1
)
print("f1 scores:", scores)
print("Mean f1 scores:", scores.mean())
print("Standard deviation:", scores.std())

# Tuning Hyperparameters using GridsearchCV:
from sklearn.model_selection import GridSearchCV
param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__class_weight": [None, "balanced"]
}


grid= GridSearchCV(
    LR_model,
    param_grid,
    cv=cv,
    scoring= 'f1',
    n_jobs=-1
)

grid.fit(X_train, Y_train)
print("Best Parameters:", grid.best_params_)
print("best cv f1:", grid.best_score_)

best_model= grid.best_estimator_
# y_pred= best_model.predict(X_test)
# print(classification_report(Y_test, y_pred))
# print(accuracy_score(Y_test, y_pred))
# print(confusion_matrix(Y_test, y_pred))

# Checking overfitting comparing training and cross validation performance:
from sklearn.model_selection import cross_val_score
from sklearn.metrics import f1_score

# training performance
y_train_pred= best_model.predict(X_train)
train_f1= f1_score(Y_train, y_train_pred)

# 5-fold cross validation Performance:
cv_scores= cross_val_score(
    best_model,
    X_train, Y_train,
    cv=cv,
    scoring='f1',
    n_jobs=-1
)

print("Training f1:", round(train_f1,3))
print("Mean cv f1:", round(cv_scores.mean(),3))
print("cv standard deviation:", round(cv_scores.std(),3))


# Tune the decision threshold: Explore whether you can improve precision,
# while maintaining acceptable churn recall

from sklearn.metrics import precision_score, recall_score, f1_score

X_trian2, X_val, Y_train2, Y_val= train_test_split(
    X_train, Y_train,
    test_size=0.2,
    random_state=42,
    stratify= Y_train
)

best_model.fit(X_trian2, Y_train2)

# Predict churn probabilities on validation data
y_prob= best_model.predict_proba(X_val)[:,1]

# trying different thresholds:
for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
    y_pred= (y_prob >= threshold).astype(int)

    print(
        f"threshold={threshold:.1f}|"
        f"precision={precision_score(Y_val, y_pred):.3f}|"
        f"recall={recall_score(Y_val, y_pred):.3f}|"
        f"f1_score={f1_score(Y_val, y_pred):.3f}|"
    )

# Predicting churn probabilities on unseen test data
y_prob = best_model.predict_proba(X_test)[:, 1]

# Apply chosen threshold
threshold = 0.5
y_pred= (y_prob >= threshold).astype(int)

# Evaluate final performance
print(confusion_matrix(Y_test, y_pred))
print(classification_report(Y_test, y_pred))



