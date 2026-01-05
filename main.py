
# Diabetes Risk Analysis Project

# STEP 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# STEP 2: Load Dataset
df = pd.read_csv("diabetes.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# STEP 3: Data Cleaning
# Replace invalid 0 values with NaN
medical_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[medical_cols] = df[medical_cols].replace(0, np.nan)

# Fill missing values with median (analyst-friendly approach)
for col in medical_cols:
    df[col].fillna(df[col].median(), inplace=True)

print("\nMissing Values After Cleaning:\n", df.isnull().sum())

# STEP 4: Exploratory Data Analysis (EDA)
plt.figure(figsize=(6,4))
sns.countplot(x='Outcome', data=df)
plt.title("Diabetes Outcome Distribution")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x='Outcome', y='Glucose', data=df)
plt.title("Glucose vs Diabetes")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x='Outcome', y='BMI', data=df)
plt.title("BMI vs Diabetes")
plt.show()

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# STEP 5: Rule-Based Diabetes Risk Score
def calculate_risk(row):
    score = 0
    if row['Glucose'] > 140:
        score += 2
    if row['BMI'] > 30:
        score += 2
    if row['Age'] > 35:
        score += 1
    if row['BloodPressure'] > 80:
        score += 1
    if row['Pregnancies'] > 2:
        score += 1
    return score

df['RiskScore'] = df.apply(calculate_risk, axis=1)

# STEP 6: Risk Category Assignment
def risk_category(score):
    if score <= 2:
        return 'Low Risk'
    elif score <= 4:
        return 'Medium Risk'
    else:
        return 'High Risk'

df['RiskCategory'] = df['RiskScore'].apply(risk_category)

print("\nRisk Category Distribution:\n", df['RiskCategory'].value_counts())

# STEP 7: Risk Category Visualization
plt.figure(figsize=(6,4))
sns.countplot(x='RiskCategory', data=df,
              order=['Low Risk', 'Medium Risk', 'High Risk'])
plt.title("Diabetes Risk Category Distribution")
plt.show()

# STEP 8: Risk vs Actual Outcome Analysis
risk_outcome = pd.crosstab(df['RiskCategory'], df['Outcome'], normalize='index')
print("\nRisk Category vs Actual Diabetes Outcome:\n", risk_outcome)

risk_outcome.plot(kind='bar', stacked=True, figsize=(6,4))
plt.title("Risk Category vs Diabetes Outcome")
plt.ylabel("Proportion")
plt.show()

# STEP 9: Key Analytical KPIs
high_risk_pct = (df['RiskCategory'] == 'High Risk').mean() * 100
avg_glucose = df['Glucose'].mean()
avg_bmi = df['BMI'].mean()

print("\nKEY ANALYTICS INSIGHTS")
print(f"Percentage of High-Risk Patients: {high_risk_pct:.2f}%")
print(f"Average Glucose Level: {avg_glucose:.2f}")
print(f"Average BMI: {avg_bmi:.2f}")

print("\nANALYST SUMMARY:")
print("- Risk scoring highlights patients needing attention")
print("- Glucose and BMI are dominant risk contributors")
print("- Project supports descriptive & diagnostic analytics")

df.to_csv("diabetes_final.csv", index=False)

