
# Salary Prediction System

## Project Overview
Salary Prediction is a Machine Learning project that predicts an employee's estimated annual salary based on personal and professional information.

## Project Objective
The main goal is to build a regression model that estimates employee salaries using:
- Age
- Gender
- Education Level
- Job Title
- Years of Experience

## Dataset
The dataset contains employee information and salary records.

Data preprocessing includes:
- Handling missing values.
- Removing duplicated records.
- Encoding categorical features.
- Preparing numerical features.

## Machine Learning Model
The project uses Extra Trees Regressor to predict salaries.

The model was selected after comparing multiple regression algorithms.

## Model Evaluation

| Metric | Result |
|---|---:|
| MAE | 9553.72 |
| RMSE | 14466.23 |
| R2 Score | 0.9236 |

## Application
The project includes an interactive Streamlit application where users can enter employee information and receive an estimated salary.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib

## How to Run

1. Install the required libraries:

```bash
pip install -r requirements.txt
```

2. Run the application:

```bash
streamlit run app.py
```

## Project Files
- app.py
- salary_model.pkl
- salary_preprocessor.pkl
- Salary_Data.csv
- salary_cleaned.csv
- model_evaluation_results.csv
- requirements.txt
