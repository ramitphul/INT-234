# train_and_save_model.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pickle
import os

DATA_PATH = "heart_disease.csv"   # place CSV in the same folder
MODEL_PATH = "heart_model.pkl"

# Load data
df = pd.read_csv(DATA_PATH)

# Try to detect target column (fallback to last column)
possible_targets = [c for c in df.columns if c.lower() in ['target','heartdisease','diagnosis','outcome','label','status']]
target_col = possible_targets[0] if possible_targets else df.columns[-1]
print("Using target column:", target_col)

X = df.drop(columns=[target_col]).copy()
y = df[target_col].copy()

# Basic preprocessing: convert categoricals -> dummies, fill na with median
obj_cols = X.select_dtypes(include=['object','category']).columns.tolist()
if obj_cols:
    X = pd.get_dummies(X, columns=obj_cols, drop_first=True)
X = X.fillna(X.median())

# Train a simple RandomForest (quick)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight=None)
clf.fit(X_train, y_train)

# Save model + columns list as a dict
to_save = {"model": clf, "columns": X.columns.tolist()}
with open(MODEL_PATH, "wb") as f:
    pickle.dump(to_save, f)

print("Saved model to", MODEL_PATH)
print("Model test accuracy (quick):", clf.score(X_test, y_test))

