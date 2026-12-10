"""
Data Science Tool Mastery Project
Tools: Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
Install: pip install -r requirements.txt
Run: python analysis.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("outputs", exist_ok=True)
sns.set_theme(style="whitegrid")

# 1. Pandas: load and inspect a real-world dataset
dataset = load_diabetes(as_frame=True)
df = dataset.frame.copy()
print("Dataset shape:", df.shape)
print("\\nData types:\\n", df.dtypes)
print("\\nMissing values:\\n", df.isna().sum())
print("\\nDescriptive statistics:\\n", df.describe())

# 2. NumPy: numerical summaries
values = df["target"].to_numpy()
print("\\nNumPy target mean:", np.mean(values))
print("NumPy target standard deviation:", np.std(values))
print("NumPy target median:", np.median(values))

# 3. Data cleaning and feature exploration
df = df.drop_duplicates()
X = df.drop(columns="target")
y = df["target"]
correlations = df.corr(numeric_only=True)["target"].drop("target")
print("\\nFeature correlations:\\n", correlations.sort_values(key=abs, ascending=False))

# 4. Matplotlib / Seaborn visualizations
plt.figure(figsize=(8, 5))
sns.histplot(df["target"], bins=25, kde=True)
plt.title("Distribution of Target")
plt.tight_layout()
plt.savefig("outputs/target_distribution.png", dpi=160)
plt.close()

plt.figure(figsize=(8, 5))
sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png", dpi=160)
plt.close()

# 5. Scikit-learn: split, train, evaluate and compare models
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    "Random Forest": RandomForestRegressor(
        n_estimators=250, random_state=42
    )
}
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"\\n{name}")
    print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
    print("RMSE:", round(mean_squared_error(y_test, predictions) ** 0.5, 2))
    print("R2:", round(r2_score(y_test, predictions), 3))

print("\\nCharts saved in outputs/.")
