
# =====================================================
# WEEK 4: HR METRICS & PREDICTIVE ANALYTICS
# STEP 2: DATA PREPROCESSING
# Project: Employee Performance Prediction
# =====================================================

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib

# 1. Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BASE_DIR.parent

DATASET_PATH = (
    BASE_DIR / "Dataset" / "HR_Employee_Cleaned_Data.csv"
)

OUTPUT_PATH = BASE_DIR / "Dataset"

# 2. Load dataset
df = pd.read_csv(DATASET_PATH)

print("HR Dataset Loaded Successfully")
print("Original Shape:", df.shape)

# 3. Select features and target
features = [
    "Age",
    "Gender",
    "Department",
    "Job_Role",
    "Salary",
    "Experience_Years",
    "Attendance_Percentage"
]

target = "Performance_Rating"

X = df[features].copy()
y = df[target].copy()

# 4. Check missing values
print("\nMissing Values Before Processing:")
print(X.isnull().sum())

# 5. Identify numerical and categorical columns
numerical_features = [
    "Age",
    "Salary",
    "Experience_Years",
    "Attendance_Percentage"
]

categorical_features = [
    "Gender",
    "Department",
    "Job_Role"
]

# 6. Numerical preprocessing
numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 7. Categorical preprocessing
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 8. Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 9. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 10. Fit preprocessing on training data only
X_train_processed = preprocessor.fit_transform(X_train)

# Apply same transformations to test data
X_test_processed = preprocessor.transform(X_test)

# 11. Save processed datasets
joblib.dump(X_train_processed, OUTPUT_PATH / "X_train.pkl")
joblib.dump(X_test_processed, OUTPUT_PATH / "X_test.pkl")

y_train.to_csv(OUTPUT_PATH / "y_train.csv", index=False)
y_test.to_csv(OUTPUT_PATH / "y_test.csv", index=False)

joblib.dump(preprocessor, OUTPUT_PATH / "preprocessor.pkl")

# 12. Display results
print("\nProcessed Training Shape:", X_train_processed.shape)
print("Processed Testing Shape:", X_test_processed.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting Target Distribution:")
print(y_test.value_counts().sort_index())

print("\nPreprocessing Completed Successfully!")
