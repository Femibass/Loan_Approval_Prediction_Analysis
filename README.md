# 🏦 Loan Approval Prediction Analysis Report

This report summarizes the comprehensive analysis and modeling process for predicting loan approvals based on applicant data.

## 📊 Project Overview

The goal of this project is to develop a machine learning model that can predict whether a loan application will be approved or not based on various applicant characteristics and financial information.

## 🔍 Data Analysis & Preprocessing Steps

### 1. 📥 Data Loading and Initial Exploration
- Imported the loan dataset and performed initial exploration. Data from [Aman Kharwal](https://amanxai.com/2023/05/15/loan-approval-prediction-using-python)
- Checked for null values in the dataset
- Dropped the `Loan_ID` column as it's not relevant for prediction

### 2. 🧹 Data Cleaning
- **Categorical Features**: Filled missing values with mode (most frequent value)
- **Numerical Features**: Filled missing values with median values

### 3. 📈 Exploratory Data Analysis (EDA)
- Analyzed loan status distribution by various categories
- Examined relationships between features like Gender, Education, and Loan Status etc
- Conducted detailed analysis of applicant demographics and financial characteristics

### 4. 📊 Data Visualization
- Created box plots to visualize relationships between:
  - `Loan_Status` vs `ApplicantIncome`
  - `Loan_Status` vs `CoapplicantIncome`
- Generated correlation heatmap to identify feature relationships
- Removed outliers for better visualization quality

### 5. 🧮 Statistical Analysis
- Calculated Interquartile Range (IQR) for `ApplicantIncome` and `CoapplicantIncome`
- Identified and handled outliers in income data

### 6. 🔄 Data Preprocessing
- **Encoding**: Used `LabelEncoder()` to convert categorical variables to numerical values
- **Scaling**: Applied `StandardScaler()` to normalize numerical features:
  - `ApplicantIncome`
  - `CoapplicantIncome`
  - `LoanAmount`
  - `Loan_Amount_Term`
  - `Credit_History`

## 🤖 Model Training and Evaluation

Multiple models were trained and compared for performance:

| Model | Accuracy |
|-------|----------|
| **Support Vector Classifier (SVC)** | **0.83** 🥇 |
| **Logistic Regression** | **0.83** 🥇 |
| **Gaussian Naive Bayes** | **0.83** 🥇 |
| **Gradient Boosting Classifier** | 0.80 |
| **Random Forest Classifier** | 0.78 |
| **K-Nearest Neighbors** | 0.78 |
| **Decision Tree Classifier** | 0.74 |

### 📈 Best Performing Models (83% Accuracy)
1. **SVC** - Support Vector Classifier
2. **Logistic Regression**
3. **Gaussian Naive Bayes**

## 💾 Model Deployment

### 1. 📦 Model Export
- Exported the Gaussian Naive Bayes model using `pickle`
- Saved as [loan_approval_model.pkl](file://C:\Users\AD\Documents\Data_Analysis_Projects\Loan_Approval_Prediction\loan_approval_model.pkl)

### 2. 🔧 Custom Prediction Function
- Created [predict_loan_approval()](file://C:\Users\AD\Documents\Data_Analysis_Projects\Loan_Approval_Prediction\loan_approval_app.py#L5-L32) function to handle user inputs
- Function accepts all required features and returns loan approval status

### 3. 🚀 Gradio Interface
- Developed Gradio app for easy model testing
- Interface allows users to input all relevant loan application data
- Provides instant prediction of loan approval status

## 🔑 Key Predictive Features

Based on correlation analysis, the most important features for loan approval prediction are:
- `ApplicantIncome` 💰
- `CoapplicantIncome` 💰
- `Credit_History` 📜
- `LoanAmount` 💵
- `Loan_Amount_Term` 📅

## 🎯 Conclusion

This analysis successfully developed a robust loan approval prediction system with 83% accuracy. The model can effectively help financial institutions make preliminary loan approval decisions based on applicant data. The top-performing models (SVC, Logistic Regression, and Gaussian Naive Bayes) all achieved the same high accuracy level, providing multiple reliable options for deployment.

## Gradio App

![Loan Approval Prediction App](Figures/fig1.png)
![Loan Approval Prediction App](Figures/fig2.png)
![Loan Approval Prediction App](Figures/fig3.png)
## 🚀 Future Improvements

1. Perform hyperparameter tuning to optimize model performance
2. Implement feature importance analysis for better interpretability
3. Consider ensemble methods to potentially improve accuracy further
4. Add more extensive validation and testing procedures
5. Implement model monitoring for production deployment
6. Consider using API or cloud deployment for seamless integration e.g. using `Flask` or `FastAPI`,  or deploying to `AWS` or `Google Cloud`