import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("titanic.csv")

# ---------------- CLEANING ----------------
df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df.drop("Cabin", axis=1, inplace=True)

print("Missing Values After Cleaning:\n")
print(df.isnull().sum())

# ---------------- VISUALIZATION 1 ----------------
plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.show()

# ---------------- VISUALIZATION 2 ----------------
plt.figure(figsize=(6,4))
sns.countplot(x="Survived", hue="Sex", data=df)
plt.title("Survival by Gender")
plt.show()

# ---------------- VISUALIZATION 3 ----------------
plt.figure(figsize=(8,5))
sns.histplot(df["Age"], bins=30, kde=True)
plt.title("Age Distribution of Passengers")
plt.show()

# ---------------- INSIGHT ----------------
print("\nBasic Insights:")
print("Total Passengers:", len(df))
print("Average Age:", df["Age"].mean())
print("Survival Rate:", df["Survived"].mean())