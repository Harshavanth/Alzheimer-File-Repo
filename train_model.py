import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import VotingClassifier, RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score

# =========================
# Load Dataset (NEW CSV)
# =========================
data = pd.read_csv("oasis_longitudinal.csv")

# =========================
# Encode Categorical Columns
# =========================
le_gender = LabelEncoder()
le_hand = LabelEncoder()

data["Gender"] = le_gender.fit_transform(data["Gender"])  # F/M → 0/1
data["Hand"] = le_hand.fit_transform(data["Hand"])        # R/L → 0/1

# =========================
# Separate Features & Target
# =========================
X = data[["Visit", "MR Delay", "Gender", "Hand", "Age"]]
y = data["Group"]   # TARGET

# =========================
# Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# Feature Scaling
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# Voting Classifier
# =========================
clf1 = AdaBoostClassifier(n_estimators=100, random_state=42)
clf2 = RandomForestClassifier(n_estimators=100, random_state=42)

model = VotingClassifier(
    estimators=[("ada", clf1), ("rf", clf2)],
    voting="soft"
)

# =========================
# Train Model
# =========================
model.fit(X_train, y_train)

# =========================
# Evaluate
# =========================
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# =========================
# Save Model & Scaler
# =========================
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("model.pkl and scaler.pkl created successfully")
