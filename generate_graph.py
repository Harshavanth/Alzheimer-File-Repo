import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("oasis_longitudinal.csv")

# =========================
# CREATE STATIC FOLDER
# =========================
os.makedirs("static", exist_ok=True)

# =========================
# CLASS DISTRIBUTION (PIE)
# =========================
class_counts = df["Group"].value_counts()

plt.figure(figsize=(6, 6))
plt.pie(
    class_counts.values,
    labels=class_counts.index,
    autopct="%1.1f%%",
    startangle=140
)
plt.title("Outcome Distribution")
plt.tight_layout()
plt.savefig("static/pie.png")
plt.close()

# =========================
# CORRELATION MATRIX
# =========================
numeric_df = df.select_dtypes(include=["int64", "float64"])
corr = numeric_df.corr()

plt.figure(figsize=(7, 6))
sns.heatmap(
    corr,
    cmap="coolwarm",
    square=True,
    cbar=True
)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig("static/correlation.png")
plt.close()
