import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Create output folder
os.makedirs("output", exist_ok=True)

# ----------------------------
# 1. Load Dataset
# ----------------------------
df = pd.read_csv("CarPrice_Assignment.csv")

print("Dataset Info:")
print(df.info())
print(df.head())

# ----------------------------
# 2. Handle Missing Values
# ----------------------------
for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# ----------------------------
# 3. Drop useless columns (if any)
# ----------------------------
if "car_ID" in df.columns:
    df.drop(columns=["car_ID"], inplace=True)

# ----------------------------
# 4. Convert categorical → numeric
# ----------------------------
df = pd.get_dummies(df, drop_first=True)

# ----------------------------
# 5. Split Features & Target
# ----------------------------
target_column = "price"

X = df.drop(columns=[target_column])
y = df[target_column]

# ----------------------------
# 6. Train-Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 7. Train Model
# ----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ----------------------------
# 8. Predictions
# ----------------------------
y_pred = model.predict(X_test)

# ----------------------------
# 9. Evaluation
# ----------------------------
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.2f}")

# ----------------------------
# 10. Visualization
# ----------------------------

# Actual vs Predicted
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Prices")
plt.savefig("output/actual_vs_predicted.png")
plt.close()

# Residual Plot
residuals = y_test - y_pred

plt.figure()
sns.histplot(residuals, kde=True)
plt.title("Residual Distribution")
plt.savefig("output/residual_plot.png")
plt.close()

# ----------------------------
# 11. Feature Importance (coefficients)
# ----------------------------
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
}).sort_values(by="Coefficient", ascending=False)

print("\nTop Influencing Features:")
print(coefficients.head(10))

print("\nPlots saved in output/")