import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("data/cleaned_titanic.csv")

# Dataset information
print(df.info())

# Statistical summary
print("\nStatistical Summary:\n")
print(df.describe())

# Correlation matrix
print("\nCorrelation:\n")
print(df.corr(numeric_only=True))

# -----------------------------
# Visualization 1
# Survival by Gender
# -----------------------------
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Gender")
plt.savefig("images/survival_by_gender.png")
plt.show()

# -----------------------------
# Visualization 2
# Passenger Class vs Survival
# -----------------------------
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Passenger Class vs Survival")
plt.savefig("images/class_vs_survival.png")
plt.show()

# -----------------------------
# Visualization 3
# Age Distribution
# -----------------------------
sns.histplot(df['Age'], bins=20, kde=True)
plt.title("Age Distribution")
plt.savefig("images/age_distribution.png")
plt.show()

# -----------------------------
# Visualization 4
# Fare Distribution
# -----------------------------
sns.boxplot(x=df['Fare'])
plt.title("Fare Distribution")
plt.savefig("images/fare_distribution.png")
plt.show()

print("\nEDA Project Completed Successfully")