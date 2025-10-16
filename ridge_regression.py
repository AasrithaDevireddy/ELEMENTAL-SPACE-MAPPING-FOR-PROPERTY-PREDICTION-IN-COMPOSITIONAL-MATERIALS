import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import re

# -------------------
# Load dataset
# -------------------
data = pd.read_csv("template_compositions_noindex.csv")
feature_cols = ["Al","C","Co","Cr","Hf","Mo","Nb","Si","Ta","Ti","V","W","Zr"]
X = data[feature_cols].values
y = data["CTvMPa"].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# -------------------
# Train Ridge Regression
# -------------------
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
y_pred = ridge.predict(X_test)

# -------------------
# Evaluation
# -------------------
print("========== Ridge Regression Results ==========")
print("MSE:", mean_squared_error(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R² :", r2_score(y_test, y_pred))

# -------------------
# Corrected parser function
# -------------------
def parse_formula(formula, normalize=True):
    fractions = {el: 0 for el in feature_cols}  # default 0 for all elements
    matches = re.findall(r'([A-Z][a-z]?)([0-9\.]*)', formula)
    for el, val in matches:
        if el in fractions:
            fractions[el] = float(val) if val else 0.0  # missing numbers = 0

    vec = np.array([fractions[el] for el in feature_cols], dtype=float)

    # Optional: normalize so fractions sum to 1
    if normalize and vec.sum() != 0:
        vec = vec / vec.sum()

    return vec

# -------------------
# User input prediction
# -------------------
while True:
    user_in = input("\nEnter formula or 13 comma-separated values, or 'exit': ")
    if user_in.lower() == "exit":
        break
    try:
        # Try numeric input first
        try:
            vals = np.array([float(x) for x in user_in.split(",")])
            if len(vals) != len(feature_cols):
                print(f"Error: Expected {len(feature_cols)} values")
                continue
        except:
            # If numeric conversion fails, parse as formula
            vals = parse_formula(user_in)

        # Scale and predict
        vals_scaled = scaler.transform([vals])
        pred = ridge.predict(vals_scaled)[0]
        print(f"Predicted CTvMPa: {pred:.4f}")
    except Exception as e:
        print("Error:", e)
