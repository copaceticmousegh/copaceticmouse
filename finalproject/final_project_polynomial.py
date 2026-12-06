
# ============================================================
# CONCRETE COMPRESSIVE STRENGTH PREDICTION
# POLYNOMIAL REGRESSION
# ============================================================

# 1. Import libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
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

print("Dataset Shape:", X.shape)

print("\nFirst Five Rows:")
print(X.head())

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
# 5. Create Polynomial Regression Model
# ============================================================

# Degree 2 creates squared and interaction terms

model = Pipeline([
    ("polynomial", PolynomialFeatures(
        degree=3,
        include_bias=False
    )),

    ("scaler", StandardScaler()),

    ("regression", LinearRegression())
])

# ============================================================
# 6. Train the model
# ============================================================

model.fit(X_train, y_train)

# ============================================================
# 7. Make predictions
# ============================================================

y_train_pred = model.predict(X_train)

y_test_pred = model.predict(X_test)

# ============================================================
# 8. Evaluate model performance
# ============================================================

mae = mean_absolute_error(y_test, y_test_pred)

mse = mean_squared_error(y_test, y_test_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_test_pred)

print("\n========== POLYNOMIAL REGRESSION RESULTS ==========")

print("MAE:", round(mae, 3))

print("MSE:", round(mse, 3))

print("RMSE:", round(rmse, 3))

print("R-squared:", round(r2, 4))

# ============================================================
# 9. Display regression coefficients
# ============================================================

poly = model.named_steps["polynomial"]

regression = model.named_steps["regression"]

feature_names = poly.get_feature_names_out(X.columns)

coefficients = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": regression.coef_.flatten()
})

print("\n========== POLYNOMIAL COEFFICIENTS ==========")

print(coefficients)

print("\nIntercept:", regression.intercept_)

# ============================================================
# 10. Compare actual and predicted values
# ============================================================

results = pd.DataFrame({
    "Actual Strength": y_test.values.flatten(),
    "Predicted Strength": y_test_pred.flatten()
})

print("\n========== ACTUAL VS PREDICTED ==========")

print(results.head(10))

# ============================================================
# 11. Plot Actual vs Predicted Values
# ============================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test.values.flatten(),
    y_test_pred.flatten(),
    color="blue",
    alpha=0.6
)

plt.plot(
    [
        y_test.values.min(),
        y_test.values.max()
    ],
    [
        y_test.values.min(),
        y_test.values.max()
    ],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual Compressive Strength (MPa)")

plt.ylabel("Predicted Compressive Strength (MPa)")

plt.title("Polynomial Regression: Actual vs Predicted")

plt.grid(True)

plt.tight_layout()

plt.show()

# ============================================================
# 12. Plot residuals
# ============================================================

residuals = (
    y_test.values.flatten() -
    y_test_pred.flatten()
)

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test_pred.flatten(),
    residuals,
    color="green",
    alpha=0.6
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.xlabel("Predicted Strength (MPa)")

plt.ylabel("Residuals (MPa)")

plt.title("Polynomial Regression: Residual Plot")

plt.grid(True)

plt.tight_layout()

plt.show()

# ============================================================
# 13. Plot feature coefficients
# ============================================================

plt.figure(figsize=(10, 8))

top_coefficients = (
    coefficients
    .assign(Absolute=lambda df: abs(df["Coefficient"]))
    .nlargest(20, "Absolute")
    .sort_values("Coefficient")
)

sns.barplot(
    data=top_coefficients,
    x="Coefficient",
    y="Feature",
    color="steelblue"
)

plt.title("Top 20 Polynomial Regression Coefficients")

plt.xlabel("Coefficient Value")

plt.ylabel("Polynomial Features")

plt.tight_layout()

plt.show()




# compare order


# ============================================================
# COMPARE POLYNOMIAL DEGREES
# ============================================================

degrees = [1, 2, 3]

comparison = []

for degree in degrees:

    model = Pipeline([
        ("polynomial", PolynomialFeatures(
            degree=degree,
            include_bias=False
        )),

        ("scaler", StandardScaler()),

        ("regression", LinearRegression())
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    comparison.append({
        "Degree": degree,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

comparison_df = pd.DataFrame(comparison)

print("\n========== MODEL COMPARISON ==========")

print(comparison_df.round(4))

# Plot R-squared comparison

plt.figure(figsize=(8, 5))

sns.barplot(
    data=comparison_df,
    x="Degree",
    y="R2",
    color="steelblue"
)

plt.title("Polynomial Regression: R-squared Comparison")

plt.xlabel("Polynomial Degree")

plt.ylabel("R-squared")

plt.tight_layout()

plt.show()
