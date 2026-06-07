import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier

# -------------------------------------------------------------------------
# STEP 1: Simulate a Typical Business Dataset
# -------------------------------------------------------------------------
# In reality, you would load this from SQL or a CSV (e.g., pd.read_csv())
np.random.seed(42)
n_samples = 5000

data = pd.DataFrame({
    'customer_id': range(1, n_samples + 1),
    'tenure_months': np.random.randint(1, 72, size=n_samples),
    'monthly_charges': np.random.uniform(20.0, 120.0, size=n_samples),
    'total_charges': np.random.uniform(100.0, 8000.0, size=n_samples),
    'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], size=n_samples, p=[0.5, 0.3, 0.2]),
    'tech_support': np.random.choice(['Yes', 'No'], size=n_samples, p=[0.4, 0.6]),
    # Churn is highly imbalanced (e.g., ~15% churn rate)
    'churn': np.random.choice([0, 1], size=n_samples, p=[0.85, 0.15]) 
})

# -------------------------------------------------------------------------
# STEP 2: Separate Features and Target, and Split Data
# -------------------------------------------------------------------------
X = data.drop(columns=['customer_id', 'churn'])
y = data['churn']

# Stratify=y ensures both training and testing sets have the same 15% churn ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------------------------------------------------
# STEP 3: Define Preprocessing Steps (The Pipeline Core)
# -------------------------------------------------------------------------
# Identify numeric and categorical columns
numeric_features = ['tenure_months', 'monthly_charges', 'total_charges']
categorical_features = ['contract_type', 'tech_support']

# Numerical transformer: Standardize features by removing the mean and scaling to unit variance
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

# Categorical transformer: One-hot encode strings into binary columns
categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore')) 
])

# Combine preprocessing steps using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# -------------------------------------------------------------------------
# STEP 4: Build the Complete Machine Learning Pipeline
# -------------------------------------------------------------------------
# Calculate scale_pos_weight to handle the 85/15 class imbalance
# formula: sum(negative instances) / sum(positive instances)
scale_weight = (len(y_train) - sum(y_train)) / sum(y_train)

clf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_weight,  # Crucial for handling class imbalance
        random_state=42,
        eval_metric='logloss'
    ))
])

# -------------------------------------------------------------------------
# STEP 5: Train the Model
# -------------------------------------------------------------------------
clf_pipeline.fit(X_train, y_train)
print("Pipeline trained successfully!\n")

# -------------------------------------------------------------------------
# STEP 6: Predict and Evaluate
# -------------------------------------------------------------------------
y_pred = clf_pipeline.predict(X_test)
# Business users care about probability scores to rank customers by risk
y_proba = clf_pipeline.predict_proba(X_test)[:, 1] 

print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))

print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")