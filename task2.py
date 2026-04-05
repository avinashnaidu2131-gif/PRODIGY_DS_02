# PRODIGY_DS_02 - Task 2 (Titanic Dataset)

import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("train.csv")

# ---------------------------
# Basic Info
# ---------------------------
print("First 5 rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

# ---------------------------
# Data Cleaning
# ---------------------------

# Fill missing Age with mean
df['Age'].fillna(df['Age'].mean(), inplace=True)

# Fill missing Embarked with mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop Cabin (too many missing values)
df.drop(columns=['Cabin'], inplace=True)

# ---------------------------
# EDA - Visualizations
# ---------------------------

# Survival Count
plt.figure()
df['Survived'].value_counts().plot(kind='bar')
plt.title("Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.savefig("survival_count.png")
plt.show()

# Gender vs Survival
plt.figure()
pd.crosstab(df['Sex'], df['Survived']).plot(kind='bar')
plt.title("Gender vs Survival")
plt.savefig("gender_survival.png")
plt.show()

# Age Distribution
plt.figure()
plt.hist(df['Age'], bins=20)
plt.title("Age Distribution")
plt.savefig("age_distribution.png")
plt.show()

# Class vs Survival
plt.figure()
pd.crosstab(df['Pclass'], df['Survived']).plot(kind='bar')
plt.title("Pclass vs Survival")
plt.savefig("pclass_survival.png")
plt.show()

print("✅ Task 2 completed successfully!")