
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "Dataset"
MODEL_DIR = BASE_DIR / "Models"

# Load the selected baseline model and preprocessor
model = joblib.load(MODEL_DIR / "best_hr_model.pkl")
preprocessor = joblib.load(DATASET_DIR / "preprocessor.pkl")

print("=" * 55)
print(" HR EMPLOYEE PERFORMANCE PREDICTION SYSTEM")
print("=" * 55)

# Get employee details
age = int(input("Enter employee age: "))
gender = input("Enter gender: ").strip()
department = input("Enter department: ").strip()
job_role = input("Enter job role: ").strip()
salary = float(input("Enter salary: "))
experience = float(input("Enter experience in years: "))
attendance = float(input("Enter attendance percentage: "))

# Validate inputs
if not 18 <= age <= 70:
    raise ValueError("Age must be between 18 and 70.")

if salary <= 0:
    raise ValueError("Salary must be greater than zero.")

if experience < 0:
    raise ValueError("Experience cannot be negative.")

if not 0 <= attendance <= 100:
    raise ValueError("Attendance must be between 0 and 100.")

# Prepare employee data in the same feature order as training
employee = pd.DataFrame([{
    "Age": age,
    "Gender": gender,
    "Department": department,
    "Job_Role": job_role,
    "Salary": salary,
    "Experience_Years": experience,
    "Attendance_Percentage": attendance
}])

# Apply preprocessing and predict
processed_employee = preprocessor.transform(employee)
prediction = model.predict(processed_employee)[0]

print("\n" + "=" * 55)
print(" PREDICTION RESULT")
print("=" * 55)

print("Predicted Performance Rating:", int(prediction), "/ 5")

rating_description = {
    1: "Rating 1",
    2: "Rating 2",
    3: "Rating 3",
    4: "Rating 4",
    5: "Rating 5"
}

print("Predicted Category:", rating_description.get(
    int(prediction), "Unknown"
))

print("\nNote: This is an experimental prediction.")
print("The model has low evaluation scores and should not")
print("be used for actual employee appraisal or decisions.")
print("=" * 55)
