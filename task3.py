import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ----------------------------
# Setup
# ----------------------------
os.makedirs("output/plots", exist_ok=True)

# ----------------------------
# 1. Load Dataset
# ----------------------------
df = pd.read_csv('CarPrice_Assignment.csv')

print("\n=== BASIC INFO ===")
print(df.info())
print(df.head())

# ----------------------------
# 2. Missing Values
# ----------------------------
print("\n=== MISSING VALUES ===")
missing = df.isnull().sum()
print(missing)

# Fill missing values
for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# ----------------------------
# 3. Summary Statistics
# ----------------------------
summary = df.describe(include="all")

with open("output/summary.txt", "w") as f:
    f.write(str(summary))

print("\nSummary saved to output/summary.txt")

# ----------------------------
# 4. Correlation Heatmap
# ----------------------------
numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(10, 8))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("output/plots/correlation_heatmap.png")
plt.close()

# ----------------------------
# 5. Distribution Plots
# ----------------------------
for col in numeric_df.columns:
    plt.figure()
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.savefig(f"output/plots/{col}_distribution.png")
    plt.close()

# ----------------------------
# 6. Boxplots (Outliers)
# ----------------------------
for col in numeric_df.columns:
    plt.figure()
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
    plt.savefig(f"output/plots/{col}_boxplot.png")
    plt.close()

# ----------------------------
# 7. Categorical Analysis
# ----------------------------
cat_cols = df.select_dtypes(include="object").columns

for col in cat_cols:
    plt.figure()
    sns.countplot(x=col, data=df)
    plt.xticks(rotation=45)
    plt.title(f"Count Plot of {col}")
    plt.savefig(f"output/plots/{col}_count.png")
    plt.close()

# ----------------------------
# 8. Pairplot (only if small dataset)
# ----------------------------
if len(df.columns) <= 8:
    sns.pairplot(df)
    plt.savefig("output/plots/pairplot.png")
    plt.close()

# ----------------------------
# 9. Basic Insights (Auto-generated)
# ----------------------------
with open("output/insights.txt", "w") as f:
    f.write("=== AUTO-GENERATED INSIGHTS ===\n\n")

    # Correlation insights
    corr = numeric_df.corr()
    strong_corr = corr.unstack().sort_values(ascending=False)

    f.write("Top Correlations:\n")
    count = 0
    for pair, value in strong_corr.items():
        if pair[0] != pair[1] and abs(value) > 0.7:
            f.write(f"{pair[0]} & {pair[1]}: {value:.2f}\n")
            count += 1
        if count >= 5:
            break

    f.write("\nSkewness:\n")
    for col in numeric_df.columns:
        skew = df[col].skew()
        if abs(skew) > 1:
            f.write(f"{col} is highly skewed ({skew:.2f})\n")

print("\nEDA completed. Check 'output/' folder.")