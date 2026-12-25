
import pandas as pd
import joblib
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "Dataset"
MODEL_DIR = BASE_DIR / "Models"
VISUAL_DIR = BASE_DIR / "Visualizations"

VISUAL_DIR.mkdir(exist_ok=True)

# Load test dataset
X_test = joblib.load(DATASET_DIR / "X_test.pkl")
y_test = pd.read_csv(DATASET_DIR / "y_test.csv").squeeze()

# Load baseline and improved models
baseline_model = joblib.load(MODEL_DIR / "best_hr_model.pkl")
improved_model = joblib.load(MODEL_DIR / "improved_hr_model.pkl")

models = {
    "Baseline Random Forest": baseline_model,
    "Improved Random Forest": improved_model
}

results = []

for name, model in models.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    balanced_accuracy = balanced_accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1 Score: {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[1, 2, 3, 4, 5],
        zero_division=0
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Balanced_Accuracy": balanced_accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

# Save comparison
comparison = pd.DataFrame(results)
comparison.to_csv(
    VISUAL_DIR / "baseline_vs_improved_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("BASELINE VS IMPROVED MODEL COMPARISON")
print("=" * 60)
print(comparison.to_string(index=False))

print("\nComparison saved successfully!")
print("STEP 6 COMPLETED!")
