import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load the COVID-19 dataset
path = "C:/Users/Lenovo/OneDrive/Documents/Python Project/Provisional_COVID-19_Deaths_by_Sex_and_Age.csv"
df = pd.read_csv(path)

# Dataset overview
print("Shape of the dataset:", df.shape)
print("\nColumns:\n", df.columns)
print("\nSummary:\n", df.describe())
print("\nInfo:\n")
print(df.info())
print("\nTop 15 Rows:\n", df.head(15))
print("\nBottom 15 Rows:\n", df.tail(15))

# Check missing values
print("\nMissing values:\n", df.isnull().sum())

# Convert relevant columns to numeric where possible
numeric_cols = ['COVID-19 Deaths', 'Total Deaths', 'Pneumonia Deaths']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop rows with missing essential values
df.dropna(subset=numeric_cols + ['Sex', 'Age Group'], inplace=True)

# Correlation and Covariance
correlation = df[numeric_cols].corr()
print("\nCorrelation Matrix:\n", correlation)

covariance = df[numeric_cols].cov()
print("\nCovariance Matrix:\n", covariance)

# Cleaned data
print("\nCleaned DataFrame:\n", df.head())

# 1. Number of Deaths by Sex
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Sex', palette='pastel')
plt.title("Death Records by Sex")
plt.xlabel("Sex")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# 2. Scatter Plot: Total Deaths vs COVID-19 Deaths
sns.scatterplot(data=df, x='Total Deaths', y='COVID-19 Deaths', hue='Sex')
plt.title("COVID-19 Deaths vs Total Deaths")
plt.xlabel("Total Deaths")
plt.ylabel("COVID-19 Deaths")
plt.tight_layout()
plt.show()

# 3. Top 7 Age Groups with Highest COVID-19 Deaths
top_age_groups = df.groupby('Age Group')['COVID-19 Deaths'].sum().sort_values(ascending=False).head(7)
sns.barplot(x=top_age_groups.values, y=top_age_groups.index, palette="Spectral")
plt.title("Top 7 Age Groups by COVID-19 Deaths")
plt.xlabel("COVID-19 Deaths")
plt.ylabel("Age Group")
plt.tight_layout()
plt.show()

# 4. Pie Chart: Death Distribution by Sex
sex_deaths = df.groupby('Sex')['COVID-19 Deaths'].sum()
plt.figure(figsize=(6, 6))
plt.pie(sex_deaths, labels=sex_deaths.index, autopct='%1.1f%%', startangle=130)
plt.title("COVID-19 Death Distribution by Sex")
plt.tight_layout()
plt.show()

# 5. Line Plot: COVID-19 Deaths over Age Groups (sorted)
age_group_order = df.groupby('Age Group')['COVID-19 Deaths'].sum().sort_values().index
sorted_df = df[df['Age Group'].isin(age_group_order)]
plt.figure(figsize=(10, 5))
sns.lineplot(data=sorted_df, x='Age Group', y='COVID-19 Deaths', estimator='sum', ci=None, marker='o')
plt.title("COVID-19 Deaths by Age Group")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 6. Correlation Heatmap
num_df = df.select_dtypes(include=np.number)
plt.figure(figsize=(10, 6))
sns.heatmap(num_df.corr(), annot=True, cmap='rocket', fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# 7. Distribution of COVID-19 Deaths
plt.figure(figsize=(10, 5))
sns.histplot(df['COVID-19 Deaths'], bins=30, kde=True, color='skyblue')
plt.title("Distribution of COVID-19 Deaths")
plt.xlabel("Number of Deaths")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# 8. Boxplot: COVID-19 Deaths by Sex
sns.boxplot(data=df, x='Sex', y='COVID-19 Deaths', palette='plasma')
plt.title("COVID-19 Deaths Distribution by Sex")
plt.xlabel("Sex")
plt.ylabel("COVID-19 Deaths")
plt.tight_layout()
plt.show()
