import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# LOAD DATA
# -----------------------------
data = pd.read_csv("patient_training_200.csv")

features = ["Age","BMI","BP","Cholesterol","Sugar","Hemoglobin","HeartRate"]
X = data[features]
y = data[["Diabetes","Heart Disease","Obesity","Anemia","Hypertension","Liver Disease"]]

# Normalize
X_norm = (X - X.min()) / (X.max() - X.min())

# Train-test split
train_size = int(0.8 * len(X_norm))
X_train, X_test = X_norm[:train_size], X_norm[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# -----------------------------
# FUZZY MEMBERSHIP FUNCTIONS
# -----------------------------
def low(x): return max(0, 1 - x)
def medium(x): return 1 - abs(x - 0.5) * 2
def high(x): return x

# -----------------------------
# FEATURE-LEVEL FUZZY SCORING
# -----------------------------
def feature_score(value, importance):
    if importance == "high":
        return high(value)
    elif importance == "medium":
        return medium(value)
    else:
        return low(value)

# -----------------------------
# DISEASE RULES (MORE DETAILED)
# -----------------------------
rules = {
    "Diabetes": {"Sugar":"high", "BMI":"medium"},
    "Heart Disease": {"BP":"high", "Cholesterol":"high", "HeartRate":"medium"},
    "Obesity": {"BMI":"high"},
    "Anemia": {"Hemoglobin":"low"},
    "Hypertension": {"BP":"high"},
    "Liver Disease": {"Cholesterol":"high", "Age":"medium"}
}

# -----------------------------
# ENSEMBLE MODELS
# -----------------------------
def model_mean(x): return np.mean(x)
def model_weighted(x, w): return np.sum(x * w) / np.sum(w)
def model_max(x): return np.max(x)

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def predict(sample):
    result = {}

    for disease, rule in rules.items():
        scores = []
        weights = []

        for feat, imp in rule.items():
            val = sample[feat]
            score = feature_score(val, imp)

            scores.append(score)
            weights.append(1.5 if imp=="high" else 1)

        scores = np.array(scores)
        weights = np.array(weights)

        # Ensemble combination
        final = (
            model_mean(scores) +
            model_weighted(scores, weights) +
            model_max(scores)
        ) / 3

        result[disease] = round(final, 3)

    return result

# -----------------------------
# USER INPUT
# -----------------------------
print("\n--- Enter Patient Details ---")

user_input = {}
for f in features:
    user_input[f] = float(input(f"{f}: "))

# Normalize using training stats
for f in features:
    user_input[f] = (user_input[f] - X[f].min()) / (X[f].max() - X[f].min())

# -----------------------------
# PREDICTION
# -----------------------------
pred = predict(user_input)

print("\n🩺 Disease Probabilities:")
values = []

for d, v in pred.items():
    values.append(v)

    if v < 0.4:
        risk = "Low"
    elif v < 0.7:
        risk = "Medium"
    else:
        risk = "High"

    print(f"{d}: {v} ({risk})")

# -----------------------------
# GRAPH
# -----------------------------
plt.figure()
plt.barh(list(pred.keys()), values)
plt.xlabel("Probability")
plt.title("Disease Risk Prediction")
plt.tight_layout()
plt.show()