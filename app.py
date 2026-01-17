from flask import Flask, render_template, request
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# =========================
# FLASK APP
# =========================
app = Flask(__name__)

# =========================
# LOAD MODEL & SCALER
# =========================
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# =========================
# GLOBAL PREDICTION COUNTS
# =========================
prediction_counts = {
    "Converted": 0,
    "Demented": 0,
    "Nondemented": 0
}

# =========================
# DYNAMIC PIE CHART
# =========================
def generate_dynamic_pie():
    labels = list(prediction_counts.keys())
    values = list(prediction_counts.values())

    plt.figure(figsize=(6, 5))
    plt.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=140
    )

    plt.title("Outcome Distribution")
    plt.legend(title="Class Distribution", loc="upper left")

    os.makedirs("static", exist_ok=True)
    plt.tight_layout()
    plt.savefig("static/pie.png")
    plt.close()

# =========================
# CORRELATION MATRIX (CORRECT & STATIC)
# =========================
def generate_correlation_matrix():
    df = pd.read_csv("oasis_longitudinal.csv")

    # Select only numeric columns safely
    numeric_df = df.select_dtypes(include=["int64", "float64"])

    # Compute correlation
    corr = numeric_df.corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        annot=False,
        square=True,
        linewidths=0.5,
        cbar=True
    )

    plt.title("Correlation Matrix", fontsize=14)

    os.makedirs("static", exist_ok=True)
    plt.tight_layout()
    plt.savefig("static/correlation.png")
    plt.close()

# =========================
# HOME PAGE
# =========================
@app.route("/")
def home():
    return render_template("index.html")

# =========================
# FORM PAGE
# =========================
@app.route("/form")
def form():
    return render_template("form.html")

# =========================
# PREDICTION
# =========================
@app.route("/predict", methods=["POST"])
def predict():

    feature_order = ["Visit", "MR_Delay", "Gender", "Hand", "Age"]

    try:
        input_data = [float(request.form[f]) for f in feature_order]
    except:
        return "Invalid input data", 400

    # Scale input
    input_scaled = scaler.transform([input_data])

    # Predict
    prediction = int(model.predict(input_scaled)[0])
    probabilities = model.predict_proba(input_scaled)[0]
    confidence = round(float(np.max(probabilities)) * 100, 2)

    if prediction == 0:
        result = "Nondemented"
        prediction_counts["Nondemented"] += 1
    elif prediction == 1:
        result = "Demented"
        prediction_counts["Demented"] += 1
    else:
        result = "Converted"
        prediction_counts["Converted"] += 1

    # Update dynamic pie chart
    generate_dynamic_pie()

    return render_template(
        "result.html",
        result=result,
        confidence=confidence
    )

# =========================
# GRAPH PAGE
# =========================
@app.route("/graph")
def graph():
    return render_template("graph.html")

# =========================
# AUTH PAGES
# =========================
@app.route("/register")
def register():
    return render_template("register.html")

@app.route("/login")
def login():
    return render_template("login.html")

# =========================
# RUN
# =========================
if __name__ == "__main__":
    app.run(debug=True)
