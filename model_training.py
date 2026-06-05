import os
import pandas as pd
import numpy as np
import joblib
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsRegressor

# Create folders
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 1. Load and save dataset
diabetes = load_diabetes()
df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
df["Progression"] = diabetes.target  # Saved purely for color mapping in 2D projections
df.to_csv("data/diabetes_tsne.csv", index=False)

X = df.drop("Progression", axis=1)

# 2. Scale features (Mandatory for t-SNE to compute joint probabilities correctly)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Fit t-SNE Manifold Mapping (Changed n_iter to max_iter to support scikit-learn 1.4+)
print("Fitting t-SNE Manifold (this may take a few moments)...")
tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42, n_jobs=-1)
X_tsne = tsne.fit_transform(X_scaled)

print("t-SNE manifold fitting complete.")

# 4. Train inductive KNN proxy model to map raw inputs to 2D t-SNE space
proxy_model = KNeighborsRegressor(n_neighbors=5, weights="distance")
proxy_model.fit(X_scaled, X_tsne)

# 5. Save artifacts
joblib.dump(proxy_model, "models/tsne_proxy_model.pkl", compress=3)
joblib.dump(scaler, "models/scaler.pkl", compress=3)

print("t-SNE proxy model and scaler saved successfully.")