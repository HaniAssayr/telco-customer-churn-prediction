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








 # Training Random forest
Rforest=  Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=300,
        class_weight='balanced',
        min_samples_leaf=2,
        random_state=42
    ))
])

rf_model= Rforest.fit(X_train, Y_train)
rf_pred= Rforest.predict(X_test)
print("Classification Report:", classification_report(Y_test, rf_pred))
print("Accuracy Score:", accuracy_score(Y_test, rf_pred))
print("Confussion Matrix:", confusion_matrix(Y_test, rf_pred))


# XGBoost
from xgboost import XGBClassifier

xgboost_m= Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', XGBClassifier(
    n_estimators=300,
    max_depth=5,
    random_state=42,
    learning_rate=0.3,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss'))
])

xgboost_m.fit(X_train, Y_train)

xgboost_pro= xgboost_m.predict_proba(X_test)[:,1]
threashold= 0.3
xgboost_pred= (xgboost_pro >= threashold).astype(int)

print("XGB Classification Report:", classification_report(Y_test, xgboost_pred, zero_division=0))
print("Xgb Accuracy Score:", accuracy_score(Y_test, xgboost_pred)*100)
print("XGb Confusion Matrix:", confusion_matrix(Y_test, xgboost_pred))

