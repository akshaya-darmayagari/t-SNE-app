import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="t-SNE Manifold Dashboard",
    page_icon="🧬",
    layout="wide"
)

# Soft Linen & Terracotta Light Theme CSS (Dropdown and widget safe)
st.markdown("""
<style>
/* App Main Container - Soft Linen Light Background */
[data-testid="stAppViewContainer"] {
    background-color: #f9f6f0;
}

/* Sidebar background styling - Muted Oatmeal */
[data-testid="stSidebar"] {
    background-color: #ede8de;
    border-right: 1px solid #dfd8cb;
}

/* Base Headings and Text Color Configuration (High Contrast Dark Slate) */
h1, h2, h3, h4, h5, h6, .stMarkdown p, label, .stMetricValue, [data-testid="stHeader"] {
    color: #0f172a !important;
    font-family: 'Segoe UI', system-ui, sans-serif;
}

/* Header container with clean Editorial styling */
.hero-banner {
    background: linear-gradient(135deg, #ffffff 0%, #f9f6f0 100%);
    padding: 30px;
    border-radius: 16px;
    border: 1px solid #dfd8cb;
    border-left: 5px solid #c2410c;
    box-shadow: 0px 10px 30px rgba(194, 65, 12, 0.03);
    margin-bottom: 30px;
}

.hero-banner h1 {
    color: #7c2d12 !important;
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 32px;
    font-weight: 700;
    margin-bottom: 5px;
}

.hero-banner p {
    color: #c2410c !important;
    font-size: 15px;
    font-weight: 500;
}

/* Styled metric card panels - Clean White Cards with soft borders */
div[data-testid="metric-container"] {
    background-color: #ffffff;
    border: 1px solid #dfd8cb;
    padding: 15px;
    border-radius: 12px;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.02);
}

/* Card panels for organizing inputs and statistics */
.input-card {
    background-color: #ffffff;
    border: 1px solid #dfd8cb;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 15px;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.02);
}

/* Action button configuration styled in Terracotta gradient */
.stButton > button {
    background: linear-gradient(135deg, #c2410c, #9a3412);
    color: white !important;
    font-weight: 700;
    border-radius: 8px;
    padding: 12px 30px;
    border: none;
    cursor: pointer;
    box-shadow: 0px 4px 15px rgba(194, 65, 12, 0.2);
    transition: all 0.2s ease;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #9a3412, #7c2d12);
    box-shadow: 0px 6px 20px rgba(194, 65, 12, 0.3);
    transform: translateY(-1px);
}
</style>
""", unsafe_allow_html=True)

# Hero Banner
st.markdown("""
<div class="hero-banner">
    <h1>t-SNE MANIFOLD EXPLORATION SUITE</h1>
    <p>Non-Linear Neighborhood Mapping • High-Dimensional Clinical Compression</p>
</div>
""", unsafe_allow_html=True)

# Load Model & Scaler safely
DIR_PATH = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(DIR_PATH, "models", "tsne_proxy_model.pkl")
scaler_path = os.path.join(DIR_PATH, "models", "scaler.pkl")
file_path = os.path.join(DIR_PATH, "data", "diabetes_tsne.csv")

try:
    proxy = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    df = pd.read_csv(file_path)
except FileNotFoundError:
    st.error("Model artifacts not found. Please run model_training.py first.")
    st.stop()

X = df.drop("Progression", axis=1)
y = df["Progression"]

# Pre-populate mean values for inputs
means = X.mean().to_dict()

# Sidebar summary infobox
with st.sidebar:
    st.markdown("### Manifold Metadata")
    st.info("**Technique:** t-SNE")
    st.info("**Perplexity:** 30")
    st.info("**Target Space:** 2D (PC1 / PC2 Equivalent)")

# ========================================
# LAYOUT: SPLIT-SCREEN GRID
# ========================================
col_control, col_display = st.columns([1, 2], gap="large")

# --- LEFT COLUMN: CONTROL & COMPRESSION PANEL ---
with col_control:
    st.markdown("### ⚙️ Projection Controller")
    st.write("Configure high-dimensional patient coordinates to compute their real-time t-SNE manifold projections.")
    
    # Nested Grouped Accordion Inputs
    with st.expander("👤 Patient Demographics & Vitals", expanded=True):
        age = st.number_input("Age (Scaled Value)", value=means["age"])
        sex = st.number_input("Sex (Scaled Value)", value=means["sex"])
        bmi = st.number_input("Body Mass Index (BMI)", value=means["bmi"])
        bp = st.number_input("Blood Pressure (bp)", value=means["bp"])

    with st.expander("🧬 Blood Serum Profiles", expanded=False):
        s1 = st.number_input("T-Cells (s1)", value=means["s1"])
        s2 = st.number_input("Low-Density Lipoproteins (s2)", value=means["s2"])
        s3 = st.number_input("High-Density Lipoproteins (s3)", value=means["s3"])
        s4 = st.number_input("Thyroid Stimulating Hormone (s4)", value=means["s4"])
        s5 = st.number_input("Lamotrigine (s5)", value=means["s5"])
        s6 = st.number_input("Blood Sugar Level (s6)", value=means["s6"])

    st.markdown("<br>", unsafe_allow_html=True)
    
    if st.button("PROJECT PATIENT TO MANIFOLD SPACE", use_container_width=True):
        raw_row = np.array([[age, sex, bmi, bp, s1, s2, s3, s4, s5, s6]])
        scaled_row = scaler.transform(raw_row)
        projected_row = proxy.predict(scaled_row)[0]

        # Present the output directly inside a glowing glass card in the controller column
        st.markdown(f"""
        <div style="
            background-color: #ffffff;
            padding: 20px;
            border-radius: 12px;
            border: 1px solid #dfd8cb;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.02);
            text-align: center;
            margin-top: 15px;">
            <h4 style="color: #c2410c !important; margin-bottom: 10px;">Manifold Mapping Coordinates</h4>
            <p style="font-size: 24px; font-weight: 700; color: #0f172a !important;">
                Dim 1: {projected_row[0]:.4f} <br>
                Dim 2: {projected_row[1]:.4f}
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.balloons()

# --- RIGHT COLUMN: INTERACTIVE VISUALIZATION & KPIS ---
with col_display:
    st.markdown("### 📊 Live Manifold Map & Stats")
    
    # Metrics row inside the display column
    kpi_col1, kpi_col2, kpi_col3 = st.columns(3)
    kpi_col1.metric("Original Features", X.shape[1], help="High dimensions")
    kpi_col2.metric("Target Space", "2D (Coordinates)", help="Reduced dimensions")
    kpi_col3.metric("Processed Cases", df.shape[0], help="Dataset record count")

    st.markdown("<br>", unsafe_allow_html=True)

    # Transform full dataset for active plotting
    X_scaled_all = scaler.transform(X)
    X_tsne_all = proxy.predict(X_scaled_all)
    
    plot_df = pd.DataFrame(X_tsne_all[:, :2], columns=["t-SNE Dimension 1", "t-SNE Dimension 2"])
    plot_df["Disease Progression"] = y

    # Render interactive Plotly scatter map
    fig_proj = px.scatter(
        plot_df, 
        x="t-SNE Dimension 1", 
        y="t-SNE Dimension 2", 
        color="Disease Progression",
        title="2D Manifold Space Projection (K-Neighbors Proxy)",
        color_continuous_scale="plasma",
        template="plotly_white"
    )
    
    fig_proj.update_layout(
        paper_bgcolor="#f9f6f0",
        plot_bgcolor="#ffffff",
        font_color="#0f172a",
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    st.plotly_chart(fig_proj, use_container_width=True)

    # Contextual Explanation Container
    st.markdown("""
    <div class="input-card">
        <h4 style="color: #c2410c !important;">💡 Neighborhood Preservation Analysis</h4>
        <p style="color: #475569 !important; font-size: 14px;">
            Unlike linear approaches like PCA, t-SNE dynamically minimizes discrepancies between the conditional probabilities of localized point pairs. This forces patients with similar clinical blood serum and physiological features to settle in tight, localized neighborhoods. The color gradient clearly highlights how patients with higher disease progression cluster in distinct sections of the manifold space.
        </p>
    </div>
    """, unsafe_allow_html=True)