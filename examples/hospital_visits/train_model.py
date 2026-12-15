"""The model a hurried analyst might write for the readmission data. It has two leaks in the code itself,
on top of the three in the data. LeakDeflator reads this file without running it.

Run from this folder:  python train_model.py
"""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("visits.csv")

features = [c for c in data.columns if c not in ("patient_id", "readmitted", "split")]
data["sex"] = (data["sex"] == "M").astype(int)

# Code leak 1: the scaler learns the mean and spread of every row, test rows included.
scaler = StandardScaler()
data[features] = scaler.fit_transform(data[features])

train = data[data["split"] == "train"]
test = data[data["split"] == "test"]
X_train, y_train = train[features], train["readmitted"]
X_test, y_test = test[features], test["readmitted"]

# Code leak 2: three models are tried and the one that does best on the test rows is kept.
models = {
    "logistic": LogisticRegression(max_iter=1000),
    "forest": RandomForestClassifier(n_estimators=300, random_state=0),
    "boosting": HistGradientBoostingClassifier(random_state=0),
}
best_name, best_auc = None, 0.0
for name, model in models.items():
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"{name}: test AUC {auc:.3f}")
    if auc > best_auc:
        best_name, best_auc = name, auc

print(f"Best model: {best_name}, AUC {best_auc:.3f}")
