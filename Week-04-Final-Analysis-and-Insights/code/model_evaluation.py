
# =====================================================
# WEEK 4: HR METRICS & PREDICTIVE ANALYTICS
# STEP 4: MODEL EVALUATION AND VISUALIZATION
# Project: Employee Performance Prediction
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize

# 1. Define paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "Dataset"
MODEL_DIR = BASE_DIR / "Models"
VISUAL_DIR = BASE_DIR / "Visualizations"

VISUAL_DIR.mkdir(exist_ok=True)

# 2. Load test data and trained model
X_test = joblib.load(DATASET_DIR / "X_test.pkl")
y_test = pd.read_csv(
    DATASET_DIR / "y_test.csv"
).squeeze()

best_model = joblib.load(
    MODEL_DIR / "best_hr_model.pkl"
)

preprocessor = joblib.load(
    DATASET_DIR / "preprocessor.pkl"
)

print("Model and testing data loaded successfully!")

# 3. Generate predictions
y_pred = best_model.predict(X_test)

# 4. Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)

balanced_accuracy = balanced_accuracy_score(
    y_test, y_pred
)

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

print("\n" + "=" * 55)
print("RANDOM FOREST MODEL EVALUATION")
print("=" * 55)

print(f"Accuracy:          {accuracy:.4f}")
print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
print(f"Macro Precision:   {precision:.4f}")
print(f"Macro Recall:      {recall:.4f}")
print(f"Macro F1-Score:    {f1:.4f}")

# 5. Classification report
classes = [1, 2, 3, 4, 5]

report = classification_report(
    y_test,
    y_pred,
    labels=classes,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

with open(
    VISUAL_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

# 6. Save evaluation metrics
metrics = pd.DataFrame([{
    "Model": "Random Forest",
    "Accuracy": accuracy,
    "Balanced_Accuracy": balanced_accuracy,
    "Macro_Precision": precision,
    "Macro_Recall": recall,
    "Macro_F1_Score": f1
}])

metrics.to_csv(
    VISUAL_DIR / "evaluation_metrics.csv",
    index=False
)

# 7. Confusion Matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=classes
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted Performance Rating")
plt.ylabel("Actual Performance Rating")
plt.tight_layout()

plt.savefig(
    VISUAL_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

# 8. ROC Curve - Multiclass One-vs-Rest
y_test_binary = label_binarize(
    y_test,
    classes=classes
)

y_prob = best_model.predict_proba(X_test)

plt.figure(figsize=(9, 7))

roc_results = []

for i, class_label in enumerate(classes):

    binary_target = y_test_binary[:, i]

    # ROC requires both positive and negative examples
    if len(np.unique(binary_target)) < 2:
        print(
            f"ROC skipped for rating {class_label}: "
            "test set does not contain both classes."
        )
        continue

    fpr, tpr, thresholds = roc_curve(
        binary_target,
        y_prob[:, i]
    )

    roc_auc = auc(fpr, tpr)

    roc_results.append({
        "Rating": class_label,
        "AUC": roc_auc
    })

    plt.plot(
        fpr,
        tpr,
        label=f"Rating {class_label} (AUC = {roc_auc:.2f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("Random Forest - Multiclass ROC Curves")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    VISUAL_DIR / "roc_curve.png",
    dpi=300
)

plt.close()

pd.DataFrame(roc_results).to_csv(
    VISUAL_DIR / "roc_auc_results.csv",
    index=False
)

# 9. Feature Importance
if hasattr(best_model, "feature_importances_"):

    feature_names = preprocessor.get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": best_model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    importance_df.to_csv(
        VISUAL_DIR / "feature_importance.csv",
        index=False
    )

    top_features = importance_df.head(15).sort_values(
        by="Importance"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    plt.title("Random Forest - Top 15 Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Features")
    plt.tight_layout()

    plt.savefig(
        VISUAL_DIR / "feature_importance.png",
        dpi=300
    )

    plt.close()

# 10. Save actual and predicted ratings
prediction_df = pd.DataFrame({
    "Actual_Rating": y_test.values,
    "Predicted_Rating": y_pred
})

prediction_df.to_csv(
    VISUAL_DIR / "prediction_results.csv",
    index=False
)

print("\nAll evaluation files generated successfully!")

print("\nSaved files in:", VISUAL_DIR)

print("\nSTEP 4 COMPLETED!")
