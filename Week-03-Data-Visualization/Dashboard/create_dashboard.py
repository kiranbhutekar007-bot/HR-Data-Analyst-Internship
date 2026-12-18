
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
WEEK3_DIR = BASE_DIR.parent

DATA_PATH = WEEK3_DIR / "Dataset" / "HR_Employee_Cleaned_Data.csv"
OUTPUT_PATH = BASE_DIR / "HR_Analytics_Dashboard.png"

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

# ==========================================
# 3. KPI CALCULATIONS
# ==========================================

total_employees = len(df)
avg_attendance = df["Attendance_Percentage"].mean()
avg_performance = df["Performance_Rating"].mean()
avg_salary = df["Salary"].mean()

# ==========================================
# 4. DASHBOARD DESIGN
# ==========================================

fig = plt.figure(figsize=(22, 16), facecolor="#F3F6FA")

fig.text(
    0.05, 0.96,
    "HR ANALYTICS DASHBOARD",
    fontsize=27,
    fontweight="bold",
    color="#172B4D"
)

fig.text(
    0.05, 0.935,
    "Workforce Overview | Employee Performance | Attendance Insights",
    fontsize=12,
    color="#64748B"
)

# ==========================================
# 5. KPI CARDS
# ==========================================

kpis = [
    ("TOTAL EMPLOYEES", f"{total_employees}", "#2563EB"),
    ("AVG ATTENDANCE", f"{avg_attendance:.1f}%", "#0D9488"),
    ("AVG PERFORMANCE", f"{avg_performance:.2f}", "#7C3AED"),
    ("AVERAGE SALARY", f"₹{avg_salary:,.0f}", "#EA580C")
]

positions = [0.05, 0.285, 0.52, 0.755]

for (label, value, color), x in zip(kpis, positions):
    ax = fig.add_axes([x, 0.81, 0.19, 0.095])
    ax.set_facecolor("white")

    for spine in ax.spines.values():
        spine.set_color("#E2E8F0")

    ax.set_xticks([])
    ax.set_yticks([])

    ax.text(
        0.08, 0.72, label,
        transform=ax.transAxes,
        fontsize=10,
        color="#64748B",
        fontweight="bold"
    )

    ax.text(
        0.08, 0.25, value,
        transform=ax.transAxes,
        fontsize=23,
        color=color,
        fontweight="bold"
    )

# ==========================================
# 6. CHART POSITIONS
# ==========================================

positions = [
    [0.05, 0.51, 0.27, 0.24],
    [0.37, 0.51, 0.27, 0.24],
    [0.69, 0.51, 0.27, 0.24],
    [0.05, 0.16, 0.27, 0.24],
    [0.37, 0.16, 0.27, 0.24],
    [0.69, 0.16, 0.27, 0.24]
]

axes = [fig.add_axes(pos) for pos in positions]

# ==========================================
# 7. GENDER DISTRIBUTION
# ==========================================

gender_counts = df["Gender"].value_counts()

axes[0].pie(
    gender_counts,
    labels=gender_counts.index,
    autopct="%1.1f%%",
    startangle=90,
    textprops={"fontsize": 9}
)

axes[0].set_title(
    "Employee Gender Distribution",
    fontsize=13,
    fontweight="bold",
    pad=12
)

# ==========================================
# 8. DEPARTMENT ANALYSIS
# ==========================================

dept = df["Department"].value_counts()

sns.barplot(
    x=dept.values,
    y=dept.index,
    hue=dept.index,
    legend=False,
    ax=axes[1],
    palette="Blues_r"
)

axes[1].set_title(
    "Employees by Department",
    fontsize=13,
    fontweight="bold"
)

axes[1].set_xlabel("Employee Count")
axes[1].set_ylabel("")

# ==========================================
# 9. PERFORMANCE ANALYSIS
# ==========================================

sns.countplot(
    data=df,
    x="Performance_Rating",
    hue="Performance_Rating",
    legend=False,
    ax=axes[2],
    palette="Purples"
)

axes[2].set_title(
    "Performance Rating Distribution",
    fontsize=13,
    fontweight="bold"
)

axes[2].set_xlabel("Performance Rating")
axes[2].set_ylabel("Employees")

# ==========================================
# 10. ATTENDANCE DISTRIBUTION
# ==========================================

sns.histplot(
    data=df,
    x="Attendance_Percentage",
    bins=10,
    kde=True,
    ax=axes[3],
    color="#0D9488"
)

axes[3].set_title(
    "Attendance Percentage Distribution",
    fontsize=13,
    fontweight="bold"
)

axes[3].set_xlabel("Attendance (%)")
axes[3].set_ylabel("Employees")

# ==========================================
# 11. ATTENDANCE VS PERFORMANCE
# ==========================================

sns.scatterplot(
    data=df,
    x="Attendance_Percentage",
    y="Performance_Rating",
    ax=axes[4],
    color="#7C3AED",
    alpha=0.75,
    s=55
)

axes[4].set_title(
    "Attendance vs Performance",
    fontsize=13,
    fontweight="bold"
)

axes[4].set_xlabel("Attendance (%)")
axes[4].set_ylabel("Performance Rating")

# ==========================================
# 12. CORRELATION HEATMAP
# ==========================================

numeric_columns = [
    "Age",
    "Salary",
    "Performance_Rating",
    "Experience_Years",
    "Attendance_Percentage"
]

corr = df[numeric_columns].corr()

sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="RdYlBu_r",
    linewidths=0.5,
    ax=axes[5],
    cbar=False,
    annot_kws={"size": 8}
)

axes[5].set_title(
    "HR Metrics Correlation",
    fontsize=13,
    fontweight="bold"
)

axes[5].tick_params(axis="x", labelrotation=35, labelsize=8)
axes[5].tick_params(axis="y", labelsize=8)

# ==========================================
# 13. FOOTER
# ==========================================

fig.text(
    0.5, 0.075,
    "HR DATA ANALYTICS PROJECT | WEEK 03 | DATA VISUALIZATION & REPORTING",
    ha="center",
    fontsize=10,
    color="#64748B"
)

# ==========================================
# 14. SAVE DASHBOARD
# ==========================================

plt.savefig(
    OUTPUT_PATH,
    dpi=300,
    facecolor=fig.get_facecolor(),
    bbox_inches="tight"
)

plt.close()

print("\nHR ANALYTICS DASHBOARD CREATED SUCCESSFULLY!")
print("Total Employees:", total_employees)
print("Average Attendance:", round(avg_attendance, 2), "%")
print("Average Performance:", round(avg_performance, 2))
print("Average Salary:", round(avg_salary, 2))
print("Dashboard Saved:", OUTPUT_PATH)
