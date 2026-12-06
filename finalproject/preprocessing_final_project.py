"""Explore and validate the concrete compressive-strength data before regression."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from ucimlrepo import fetch_ucirepo


# Load the UCI Concrete Compressive Strength dataset.
concrete = fetch_ucirepo(id=165)
X = concrete.data.features.copy()

if concrete.data.targets.shape[1] != 1:
    raise ValueError("Expected exactly one target: concrete compressive strength.")

y = concrete.data.targets.iloc[:, 0].rename("Compressive Strength (MPa)")
data = pd.concat([X, y], axis=1)

# Summarize the data and check assumptions before passing X and y to a model.
print(f"Dataset shape (rows, features): {X.shape}")
print(f"Target: {y.name}")
print("\nFirst five rows:")
print(data.head())

print("\nDescriptive statistics:")
print(data.describe().T)

print("\nMissing values by column:")
print(data.isna().sum())
print(f"\nDuplicate rows: {data.duplicated().sum()}")

if data.isna().any().any():
    raise ValueError(
        "Missing values were found. Decide on an imputation strategy using "
        "the training data only before fitting a regression model."
    )

if not np.isfinite(data.to_numpy(dtype=float)).all():
    raise ValueError("Non-finite values were found in the dataset.")

# Plot individual feature and target distributions.
columns = data.columns
n_columns = 3
n_rows = int(np.ceil(len(columns) / n_columns))
fig, axes = plt.subplots(n_rows, n_columns, figsize=(15, 4 * n_rows))
axes = np.asarray(axes).reshape(-1)

for ax, column in zip(axes, columns):
    sns.histplot(data=data, x=column, kde=True, ax=ax)
    ax.set_title(f"Distribution: {column}")

for ax in axes[len(columns):]:
    ax.set_visible(False)

fig.suptitle("Concrete Dataset Distributions", y=1.02)
fig.tight_layout()

# Boxplots help identify possible outliers; observations are not removed.
fig, ax = plt.subplots(figsize=(13, 6))
sns.boxplot(data=data, orient="h", ax=ax)
ax.set_title("Feature and Target Boxplots (Outlier Inspection)")
fig.tight_layout()

# Inspect linear pairwise associations, including potential feature correlation.
fig, ax = plt.subplots(figsize=(11, 8))
sns.heatmap(
    data.corr(numeric_only=True),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    ax=ax,
)
ax.set_title("Correlation Matrix")
fig.tight_layout()

# Show each predictor's relationship with compressive strength.
n_features = len(X.columns)
n_columns = 4
n_rows = int(np.ceil(n_features / n_columns))
fig, axes = plt.subplots(n_rows, n_columns, figsize=(16, 4 * n_rows))
axes = np.asarray(axes).reshape(-1)

for ax, feature in zip(axes, X.columns):
    sns.scatterplot(data=data, x=feature, y=y.name, alpha=0.55, ax=ax)
    ax.set_title(f"{feature} vs. {y.name}")

for ax in axes[n_features:]:
    ax.set_visible(False)

fig.suptitle("Predictors vs. Compressive Strength", y=1.02)
fig.tight_layout()
plt.show()
