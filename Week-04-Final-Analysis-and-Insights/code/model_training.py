
# =====================================================
# WEEK 4: HR METRICS & PREDICTIVE ANALYTICS
# STEP 3: MACHINE LEARNING MODEL TRAINING
# Project: Employee Performance Prediction
# =====================================================

import pandas as pd
import joblib

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "Dataset"
MODEL_DIR = BASE_DIR / "Models"

MODEL_DIR.mkdir(exist_ok=True)

# 2. Load preprocessed data
X_train = joblib.load(DATASET_DIR / "X_train.pkl")
X_test = joblib.load(DATASET_DIR / "X_test.pkl")

y_train = pd.read_csv(DATASET_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(DATASET_DIR / "y_test.csv").squeeze()

print("Preprocessed Data Loaded Successfully")

# 3. Define machine learning models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        class_weight="balanced",
        random_state=42
    )
}

# 4. Train and evaluate models
results = []

trained_models = {}

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

    trained_models[name] = model

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

# 5. Create comparison table
results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

# 6. Select best model using macro F1-score
best_model_name = results_df.loc[
    results_df["F1_Score"].idxmax(),
    "Model"
]

best_model = trained_models[best_model_name]

# 7. Save best model
joblib.dump(
    best_model,
    MODEL_DIR / "best_hr_model.pkl"
)

# Save model comparison
results_df.to_csv(
    DATASET_DIR / "model_comparison.csv",
    index=False
)

print("\nBest Model:", best_model_name)
print("Best model saved successfully!")

print("\nSTEP 3 COMPLETED!")
