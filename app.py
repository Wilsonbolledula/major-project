import streamlit as st
import pandas as pd
import io
import sys
import numpy as np
import matplotlib.pyplot as plt
import os
from main import SprintEstimationPipeline

# ----------------------------------------------------
# Page Configuration
# ----------------------------------------------------
st.set_page_config(
    page_title="Sprint Cost Estimation",
    page_icon="📊",
    layout="wide"
)

# ----------------------------------------------------
# CSS Styling
# ----------------------------------------------------
st.markdown("""
<style>

[data-testid="stAppViewContainer"]{
background: linear-gradient(135deg,#eef2ff,#e0f2fe);
}

section[data-testid="stSidebar"]{
background-color:#111827;
color:white;
}

section[data-testid="stSidebar"] *{
color:white;
}

.main-title {
font-size:36px;
font-weight:700;
color:#1f2937;
}

.sub-title {
font-size:18px;
color:#6b7280;
margin-bottom:20px;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# Sidebar
# ----------------------------------------------------
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    ["Dashboard","Dataset","Run Model","Visualizations","External Testing","About"]
)

# ----------------------------------------------------
# Title
# ----------------------------------------------------
st.markdown('<p class="main-title">Sprint-Level Cost Estimation using PSO</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Machine Learning System for Agile Sprint Effort Prediction</p>', unsafe_allow_html=True)

# ----------------------------------------------------
# Dashboard
# ----------------------------------------------------
if page == "Dashboard":

    col1,col2,col3,col4 = st.columns(4)

    col1.metric("Dataset Size","200 Sprints")
    col2.metric("Features","4")
    col3.metric("Models","4")
    col4.metric("Best Model","PSO")

    st.markdown("### Project Description")

    st.write("""
This system predicts sprint effort using **Particle Swarm Optimization (PSO)**.

Features used:

- Story Points  
- Velocity  
- Sprint Index  
- Complexity  
""")

# ----------------------------------------------------
# Dataset
# ----------------------------------------------------
elif page == "Dataset":

    df = pd.read_csv("data/raw/sprint_data.csv")

    st.markdown("### Dataset Preview")

    st.dataframe(df.head(20))

    st.markdown("### Dataset Statistics")

    st.write(df.describe())

# ----------------------------------------------------
# Run Model
# ----------------------------------------------------
elif page == "Run Model":

    st.markdown("### Run Estimation Pipeline")

    if st.button("Run Model"):

        buffer = io.StringIO()
        sys.stdout = buffer

        pipeline = SprintEstimationPipeline()
        pipeline.run()

        sys.stdout = sys.__stdout__

        st.success("Model training completed")

        st.text(buffer.getvalue())

# ----------------------------------------------------
# Visualizations
# ----------------------------------------------------
elif page == "Visualizations":

    if os.path.exists("results/metrics/model_comparison.csv"):

        st.markdown("### Model Performance")

        results = pd.read_csv("results/metrics/model_comparison.csv")

        st.dataframe(results)

        st.markdown("### Charts")

        col1,col2 = st.columns(2)

        with col1:
            st.image("results/figures/model_comparison.png")

        with col2:
            st.image("results/figures/pso_convergence.png")

        col3,col4 = st.columns(2)

        with col3:
            st.image("results/figures/actual_vs_predicted.png")

        with col4:
            st.image("results/figures/residuals_pso.png")

        st.image("results/figures/weight_comparison.png")

    else:

        st.warning("Please run the model first from the Run Model page.")

# ----------------------------------------------------
# External Testing
# ----------------------------------------------------
elif page == "External Testing":

    st.markdown("### External Dataset Testing")

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        ext_df = pd.read_csv(uploaded_file)

        st.write("Uploaded Dataset")
        st.dataframe(ext_df)

        try:

            # Save uploaded dataset temporarily
            os.makedirs("data/external", exist_ok=True)
            ext_path = "data/external/external_dataset.csv"
            ext_df.to_csv(ext_path, index=False)

            st.success("Dataset uploaded successfully")

            # ---------------------------------------
            # Run full pipeline using external dataset
            # ---------------------------------------
            st.markdown("### Running Full Pipeline")

            buffer = io.StringIO()
            sys.stdout = buffer

            pipeline = SprintEstimationPipeline()

            # Change dataset path temporarily
            pipeline.processor.data_path = ext_path

            pipeline.run()

            sys.stdout = sys.__stdout__

            st.text(buffer.getvalue())

            # ---------------------------------------
            # Show model comparison
            # ---------------------------------------
            st.markdown("### Model Comparison")

            results = pd.read_csv("results/metrics/model_comparison.csv")
            st.dataframe(results)

            # ---------------------------------------
            # Show graphs
            # ---------------------------------------
            st.markdown("### Generated Graphs")

            col1,col2 = st.columns(2)

            with col1:
                st.image("results/figures/pso_convergence.png")

            with col2:
                st.image("results/figures/model_comparison.png")

            col3,col4 = st.columns(2)

            with col3:
                st.image("results/figures/actual_vs_predicted.png")

            with col4:
                st.image("results/figures/residuals_pso.png")

            st.image("results/figures/weight_comparison.png")

        except Exception as e:

            st.error("Dataset format incorrect")

            st.write(e)

            st.write("""
Required columns:

StoryPoints
Velocity
SprintIndex
Complexity
Effort
""")
elif page == "About":

    st.markdown("## About the Project")

    st.write("""
This project presents a **Machine Learning-based approach for Sprint-Level Cost Estimation** 
in Agile Software Development using **Particle Swarm Optimization (PSO)**.

The main objective is to accurately predict the **effort required to complete a sprint**, 
which helps in better planning, resource allocation, and project management.

Traditional estimation techniques often rely on human judgment, which may lead to inaccuracies. 
This system improves estimation accuracy by using **data-driven models and optimization techniques**.
""")

    # -----------------------------------
    # Problem Statement
    # -----------------------------------
    st.markdown("### Problem Statement")

    st.write("""
Estimating effort in Agile development is a challenging task due to:

- Changing requirements
- Short sprint cycles
- Dependency on team experience
- Variability in task complexity

This project aims to overcome these challenges by using **Machine Learning and Swarm Intelligence** 
to provide reliable effort predictions.
""")

    # -----------------------------------
    # Objectives
    # -----------------------------------
    st.markdown("### Objectives")

    st.write("""
- Predict sprint effort using historical project data  
- Compare multiple models for accuracy  
- Optimize model performance using PSO  
- Provide an interactive system for real-time prediction  
- Improve decision-making in Agile project planning  
""")

    # -----------------------------------
    # Features Used
    # -----------------------------------
    st.markdown("### Features Used")

    st.write("""
The model uses the following key features:

- **Story Points (SP)** – Represents workload size  
- **Velocity (V)** – Team productivity rate  
- **Sprint Index (SI)** – Sprint number in sequence  
- **Complexity (C)** – Task difficulty level  
""")

    # -----------------------------------
    # Algorithms Used
    # -----------------------------------
    st.markdown("### Algorithms Used")

    st.write("""
- **Mean Baseline Model** – Uses average effort  
- **Velocity Baseline Model** – Based on team velocity  
- **Linear Regression** – Statistical prediction model  
- **Particle Swarm Optimization (PSO)** – Optimizes model weights  
""")

    # -----------------------------------
    # PSO Explanation
    # -----------------------------------
    st.markdown("### Particle Swarm Optimization (PSO)")

    st.write("""
PSO is a swarm intelligence algorithm inspired by the behavior of birds and fish.

It works by:

- Initializing multiple particles (solutions)
- Evaluating fitness using RMSE
- Updating particle positions and velocities
- Finding the global best solution

In this project, PSO is used to optimize the weights in the effort estimation model.
""")

    # -----------------------------------
    # Model Equation
    # -----------------------------------
    st.markdown("### Effort Estimation Model")

    st.latex(r"E = w_1 \cdot SP + w_2 \cdot V + w_3 \cdot SI + w_4 \cdot C")

    st.write("""
Where:

- w₁, w₂, w₃, w₄ are optimized weights  
- SP = Story Points  
- V = Velocity  
- SI = Sprint Index  
- C = Complexity  
""")

    # -----------------------------------
    # Evaluation Metrics
    # -----------------------------------
    st.markdown("### Evaluation Metrics")

    st.write("""
The model performance is evaluated using:

- **RMSE (Root Mean Square Error)** – Measures prediction error  
- **MAE (Mean Absolute Error)** – Average absolute error  
- **MAPE (Mean Absolute Percentage Error)** – Percentage accuracy  
- **R² Score** – Model goodness of fit  
""")

    # -----------------------------------
    # Workflow
    # -----------------------------------
    st.markdown("### System Workflow")

    st.write("""
1. Data Collection  
2. Data Preprocessing  
3. Feature Extraction  
4. Model Training  
5. PSO Optimization  
6. Effort Prediction  
7. Performance Evaluation  
""")

    # -----------------------------------
    # Technologies Used
    # -----------------------------------
    st.markdown("### Technologies Used")

    st.write("""
- Python  
- Streamlit  
- NumPy  
- Pandas  
- Matplotlib  
- Scikit-learn  
""")

    # -----------------------------------
    # Conclusion
    # -----------------------------------
    st.markdown("### Conclusion")

    st.write("""
This project demonstrates that **Particle Swarm Optimization improves sprint effort estimation accuracy** 
compared to traditional methods.

The system provides a **practical and interactive tool** for Agile teams to estimate effort efficiently 
and make better project decisions.
""")