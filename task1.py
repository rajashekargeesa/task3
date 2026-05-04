# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
# You can replace this with your own CSV file
df = pd.read_csv("Car_sales.csv")

# -----------------------------
# 🔍 Basic Data Exploration
# -----------------------------
print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())

# -----------------------------
# 🧹 Data Cleaning
# -----------------------------

# 1. Handle missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Fill numeric missing values with mean
df.fillna(df.mean(numeric_only=True), inplace=True)

# 2. Remove duplicates
df.drop_duplicates(inplace=True)

# 3. Convert date column to datetime (if exists)
if 'Date' in df.columns:
    df['Date'] = pd.to_datetime(df['Date'])

# 4. Handle outliers (simple method using IQR)
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

# -----------------------------
# 📊 Data Visualization
# -----------------------------

sns.set(style="whitegrid")

# 1. Bar Plot (Top Categories)
if 'Category' in df.columns and 'Sales' in df.columns:
    plt.figure()
    df.groupby('Category')['Sales'].sum().plot(kind='bar')
    plt.title("Total Sales by Category")
    plt.xlabel("Category")
    plt.ylabel("Sales")
    plt.show()

# 2. Line Plot (Sales Over Time)
if 'Date' in df.columns and 'Sales' in df.columns:
    plt.figure()
    df.sort_values('Date').groupby('Date')['Sales'].sum().plot()
    plt.title("Sales Trend Over Time")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.show()

# 3. Heatmap (Correlation)
plt.figure()
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# 4. Pie Chart (Category Distribution)
if 'Category' in df.columns:
    plt.figure()
    df['Category'].value_counts().plot(kind='pie', autopct='%1.1f%%')
    plt.title("Category Distribution")
    plt.ylabel("")
    plt.show()

# -----------------------------
# 📈 Insights (Print Findings)
# -----------------------------

if 'Sales' in df.columns:
    print("\n🔹 Key Insights:")

    print(f"Total Sales: {df['Sales'].sum()}")

    if 'Category' in df.columns:
        top_category = df.groupby('Category')['Sales'].sum().idxmax()
        print(f"Top Performing Category: {top_category}")

    if 'Region' in df.columns:
        top_region = df.groupby('Region')['Sales'].sum().idxmax()
        print(f"Top Performing Region: {top_region}")

# -----------------------------
# 💾 Save Cleaned Data
# -----------------------------
df.to_csv("cleaned_sales_data.csv", index=False)

print("\n✅ Data cleaning and visualization completed successfully!")