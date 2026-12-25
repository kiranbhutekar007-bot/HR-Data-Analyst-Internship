# Week 4 – HR Predictive Analytics

## Project Overview
This project focuses on using Machine Learning techniques to predict employee performance ratings based on HR data.

The project was completed as part of the **HR Data Analyst Internship**.

## Objectives
- Prepare and preprocess HR employee data.
- Apply machine learning algorithms.
- Train and evaluate predictive models.
- Compare baseline and improved models.
- Develop an employee performance prediction system.
- Visualize model evaluation results.

## Dataset Information
- Total Records: 150
- Total Columns: 11
- Training Records: 120
- Testing Records: 30
- Train-Test Ratio: 80:20

### Selected Features
- Age
- Gender
- Department
- Job Role
- Salary
- Experience Years
- Attendance Percentage

**Target Variable:** Performance Rating

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- VS Code
- Joblib

## Machine Learning Algorithms
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Tuned Random Forest Classifier

## Model Results

| Model | Test Accuracy |
|---|---:|
| Logistic Regression | 23.33% |
| Decision Tree | 16.67% |
| Random Forest | 30.00% |
| Improved Random Forest | 20.00% |

The baseline Random Forest performed better on the held-out test dataset than the improved model.

## Project Structure

```text
Week-04-HR-Predictive-Analytics/
│
├── code/
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── model_improvement.py
│   ├── improved_model_evaluation.py
│   └── final_prediction.py
│
├── Dataset/
│   ├── X_train.pkl
│   ├── X_test.pkl
│   ├── y_train.csv
│   ├── y_test.csv
│   └── preprocessor.pkl
│
├── Models/
│   ├── best_hr_model.pkl
│   └── improved_hr_model.pkl
│
├── Visualizations/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── feature_importance.png
│   └── baseline_vs_improved_comparison.csv
│
├── Report/
│
└── README.md
```

*Note: The structure above lists the main project files; retain any additional files present in your actual folders.*

## How to Run the Project

### 1. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### 2. Run Data Preprocessing

```bash
python code/data_preprocessing.py
```

### 3. Train the Machine Learning Models

```bash
python code/model_training.py
```

### 4. Evaluate the Model

```bash
python code/model_evaluation.py
```

### 5. Run Final Prediction

```bash
python code/final_prediction.py
```

Run these commands from inside the `Week-04-HR-Predictive-Analytics` folder.

## Final Prediction Example

Sample employee input:
- Age: 25
- Gender: Male
- Department: Sales
- Job Role: Sales Executive
- Salary: 30000
- Experience: 14 years
- Attendance: 96%

Example output from the tested system:

**Predicted Performance Rating: 2 / 5**

## Key Learning Outcomes
- HR data preprocessing
- Feature selection
- Machine learning model development
- Classification model evaluation
- Cross-validation
- Hyperparameter tuning
- Predictive analytics
- Data visualization

## Limitations
The dataset contains only 150 employee records, and the models achieved low evaluation scores. The predictions are experimental and intended for educational purposes only, not for actual employee appraisal or HR decisions.

## Author
**Kiran Bhutekar**

B.E. Electronics and Telecommunication Engineering

HR Data Analyst Internship

## Conclusion
This project provided practical experience in developing a machine learning-based HR analytics application, comparing predictive models, and interpreting employee performance prediction results.
