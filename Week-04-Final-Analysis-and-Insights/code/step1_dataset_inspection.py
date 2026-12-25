
import pandas as pd
from pathlib import Path

# Main internship project folder
BASE_DIR = Path(__file__).resolve().parent.parent.parent

print("Searching for HR CSV files...\n")

# Search all subfolders for CSV files
csv_files = list(BASE_DIR.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        "No CSV files found in the internship project folder."
    )

print("CSV FILES FOUND:")
for i, file in enumerate(csv_files, 1):
    print(f"{i}. {file.relative_to(BASE_DIR)}")

# Prefer a cleaned HR dataset
preferred = [
    f for f in csv_files
    if "clean" in f.stem.lower() and "hr" in f.stem.lower()
]

# Otherwise use the first available CSV
selected_file = preferred[0] if preferred else csv_files[0]

print("\nSelected Dataset:", selected_file)

# Load dataset
df = pd.read_csv(selected_file)

print("\nSUCCESS! HR Dataset Loaded Successfully")

print("\nDataset Shape:")
print(df.shape)

print("\nTotal Employees:", df.shape[0])
print("Total Features:", df.shape[1])

print("\nFirst 5 Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe(include="all"))

# Check prediction target
target = "Performance_Rating"

if target in df.columns:
    print("\nPerformance Rating Distribution:")
    print(df[target].value_counts().sort_index())
else:
    print("\nPerformance_Rating column not found!")
    print("We need to inspect the actual column names.")

print("\nSTEP 1 INSPECTION COMPLETED!") 
