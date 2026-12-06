
# ============================================================
# CONCRETE COMPRESSIVE STRENGTH PREDICTION
# MULTIPLE LINEAR REGRESSION
# ============================================================

# 1. Import libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 2. Load the dataset
# ============================================================

concrete = fetch_ucirepo(id=165)

X = concrete.data.features
y = concrete.data.targets

# Display dataset information

print("Dataset Shape:", X.shape)
print("\nFirst Five Rows:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

# ============================================================
# 3. Check for missing values
# ============================================================

print("\nMissing Values:")
print(X.isnull().sum())

print("\nTarget Missing Values:")
print(y.isnull().sum())

# ============================================================
# 4. Split data into training and testing sets
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

# ============================================================
# 5. Create and train the Linear Regression model
# ============================================================

model = LinearRegression()

model.fit(X_train, y_train)

# ============================================================
# 6. Make predictions
# ============================================================

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# ============================================================
# 7. Evaluate the model
# ============================================================

mae = mean_absolute_error(y_test, y_test_pred)

mse = mean_squared_error(y_test, y_test_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_test_pred)

print("\n========== MODEL PERFORMANCE ==========")

print("Mean Absolute Error (MAE):", round(mae, 3))

print("Mean Squared Error (MSE):", round(mse, 3))

print("Root Mean Squared Error (RMSE):", round(rmse, 3))

print("R-squared (R2):", round(r2, 3))

# ============================================================
# 8. Display regression coefficients
# ============================================================

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_.flatten()
})

print("\n========== REGRESSION COEFFICIENTS ==========")

print(coefficients)

print("\nIntercept:", model.intercept_)

# ============================================================
# 9. Compare actual and predicted values
# ============================================================

results = pd.DataFrame({
    "Actual Strength": y_test.values.flatten(),
    "Predicted Strength": y_test_pred.flatten()
})

print("\n========== ACTUAL VS PREDICTED ==========")

print(results.head(10))

# ============================================================
# 10. Plot Actual vs Predicted Values
# ============================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_test_pred,
    color="blue",
    alpha=0.6
)

plt.plot(
    [y_test.values.min(), y_test.values.max()],
    [y_test.values.min(), y_test.values.max()],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual Compressive Strength (MPa)")
plt.ylabel("Predicted Compressive Strength (MPa)")

plt.title("Actual vs Predicted Concrete Strength")

plt.grid(True)
plt.tight_layout()
plt.show()

# ============================================================
# 11. Plot residuals
# ============================================================

residuals = y_test.values.flatten() - y_test_pred.flatten()

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test_pred.flatten(),
    residuals,
    alpha=0.6,
    color="green"
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.xlabel("Predicted Strength (MPa)")
plt.ylabel("Residuals (MPa)")

plt.title("Residual Plot")

plt.grid(True)
plt.tight_layout()
plt.show()

# ============================================================
# 12. Plot feature coefficients
# ============================================================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=coefficients,
    x="Coefficient",
    y="Feature",
    color="steelblue"
)

plt.title("Linear Regression Feature Coefficients")

plt.xlabel("Coefficient Value")
plt.ylabel("Input Features")

plt.tight_layout()
plt.show()




