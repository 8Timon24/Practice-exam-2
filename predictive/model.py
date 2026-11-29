# import libraries
import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

df = pd.DataFrame(pd.read_csv("data/applicants_loan_applications.csv"))

FEATURE_COLUMNS = ['loan_amount', 'loan_interest_rate', 'loan_percent_income', 'age', 'income', 'years_work_experience', 'owns_home', 'credit_history_length_years', 'credit_score', 'previous_loan_defaults']
TARGET_COLUMN = "loan_approved"

# read CSV

X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN]

# train test split (test size = 30%; random state = 1; shuffle = True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1, shuffle=True
)

# baseline
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
y_pred_dummy = dummy.predict(X_test)

print("Baseline (majority classifier)")
print(classification_report(
    y_test, y_pred_dummy,
    target_names=["loan_not_approved", "loan_approved"],
    zero_division=0
))

# random forest
rf = RandomForestClassifier(random_state=1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("Random forest classifier")
print(classification_report(
    y_test, y_pred_rf,
    target_names=["loan_not_approved", "loan_approved"],
    zero_division=0
))