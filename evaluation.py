import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Resolve paths
DIR_PATH = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(DIR_PATH, "data", "diabetes_tsne.csv")

# Load data and scale
df = pd.read_csv(file_path)
X = df.drop("Progression", axis=1)
y = df["Progression"]

scaler = joblib.load(os.path.join(DIR_PATH, "models", "scaler.pkl"))
proxy = joblib.load(os.path.join(DIR_PATH, "models", "tsne_proxy_model.pkl"))

X_scaled = scaler.transform(X)
X_tsne_projected = proxy.predict(X_scaled)

# Plotting 2D t-SNE Manifold Projection (Alcohol vs Color Intensity)
plt.figure(figsize=(8, 6), facecolor="#f0fdf4")
ax = plt.subplot(1, 1, 1)
ax.set_facecolor("#ffffff")

scatter = ax.scatter(
    X_tsne_projected[:, 0], X_tsne_projected[:, 1],
    c=y, cmap="viridis", edgecolors='k', alpha=0.8, s=70
)

ax.set_xlabel("t-SNE Dimension 1")
ax.set_ylabel("t-SNE Dimension 2")
ax.tick_params(colors='#0f172a')
plt.title("t-SNE 2D Manifold Space Projection Map")
plt.colorbar(scatter, label="Disease Progression")
plt.grid(True, linestyle="--", alpha=0.5)
plt.show()