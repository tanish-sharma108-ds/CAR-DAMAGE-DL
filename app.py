import streamlit as st
import torch
from PIL import Image
import os
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Import model utilities
import model_utils

# Page Configuration
st.set_page_config(
    page_title="DamageLens — Deep Learning Car Damage Detection",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Modern UI Aesthetics
st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E88E5;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6c757d;
        margin-bottom: 20px;
    }
    .status-normal {
        color: #2e7d32;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .status-damaged {
        color: #d32f2f;
        font-weight: bold;
        font-size: 1.2rem;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.markdown('<div class="main-header">🚗 DamageLens — Deep Learning Car Damage Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Powered by <b>CarDamageRNb</b> (ResNet-50 | 83% Accuracy)</div>', unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.header("⚙️ Model Settings")

st.sidebar.markdown("**Active Model Architecture:**")
st.sidebar.code("CarDamageRNb (ResNet-50)")

# Weights File Path
weights_file = st.sidebar.text_input(
    "Model Weights File",
    value="final_saved_model.pth",
    help="Path to your saved final_saved_model.pth checkpoint file."
)

# Device Selection
cuda_available = torch.cuda.is_available()
device_choice = st.sidebar.radio(
    "Compute Device",
    options=["CPU", "CUDA (GPU)"] if cuda_available else ["CPU"],
    index=0 if not cuda_available else 1
)
device = "cuda" if "CUDA" in device_choice and cuda_available else "cpu"

st.sidebar.markdown("---")
st.sidebar.markdown("### 🖼️ Demo Sample Images")
sample_dir = "./sample_images"
os.makedirs(sample_dir, exist_ok=True)

sample_files = [f for f in os.listdir(sample_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))] if os.path.exists(sample_dir) else []

selected_sample_file = None
if sample_files:
    sample_choice = st.sidebar.selectbox("Select Demo Sample Image", options=["None"] + sample_files)
    if sample_choice != "None":
        selected_sample_file = os.path.join(sample_dir, sample_choice)
else:
    st.sidebar.info("💡 Place 20-30 demo images in `./sample_images/` to select them here.")

# Load Model with Cache
@st.cache_resource
def get_cached_model(weights_path, dev):
    return model_utils.load_car_damage_model(weights_path, device=dev)

model, loaded_ok, load_msg = get_cached_model(weights_file, device)

# Display Model Status Notification
if loaded_ok:
    st.sidebar.success(f"✅ Loaded '{weights_file}'")
else:
    st.sidebar.warning(load_msg)

# Main Multi-Tab Interface
tab1, tab2 = st.tabs(["🚗 Damage Detector", "📊 Model Performance & Benchmark"])

# -------------------------- TAB 1: DAMAGE DETECTOR --------------------------
with tab1:
    col_left, col_right = st.columns([1, 1])

    input_image = None
    image_source_label = "Uploaded Image"

    with col_left:
        st.subheader("1. Input Vehicle Image")

        uploaded_file = st.file_uploader("Upload Image for Damage Inspection", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            input_image = Image.open(uploaded_file).convert("RGB")
            image_source_label = "Uploaded File"
        elif selected_sample_file:
            input_image = Image.open(selected_sample_file).convert("RGB")
            image_source_label = f"Sample ({os.path.basename(selected_sample_file)})"

        if input_image is not None:
            st.image(input_image, caption=f"Active Image ({image_source_label})", use_container_width=True)
            st.caption(f"Dimensions: {input_image.size[0]} x {input_image.size[1]} px | Format: {input_image.mode}")
        else:
            st.info("👆 Upload a vehicle image or select a demo sample from the sidebar.")

    with col_right:
        st.subheader("2. AI Damage Prediction Results")

        if input_image is not None:
            with st.spinner("Analyzing image with CarDamageRNb..."):
                t0 = time.time()
                result = model_utils.predict_car_damage(model, input_image, device=device)
                inference_time_ms = (time.time() - t0) * 1000

            # Metric Cards Display
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Predicted Category", result['top_label_human'])
            with m2:
                st.metric("Confidence Score", result['confidence_pct'])
            with m3:
                st.metric("Inference Time", f"{inference_time_ms:.1f} ms")

            # Status Banner
            if result['is_damaged']:
                st.error(f"🚨 **DAMAGE DETECTED**: {result['top_label_human']} (Severity Level: {result['severity']})")
            else:
                st.success("✅ **NO DAMAGE DETECTED**: Vehicle area is in normal condition.")

            # Probability Breakdown Chart
            st.markdown("#### Category Probability Breakdown (6 Classes)")
            prob_df = pd.DataFrame({
                'Category': [model_utils.CLASS_LABELS_HUMAN.get(k, k) for k in result['all_probabilities'].keys()],
                'Probability (%)': [v * 100 for v in result['all_probabilities'].values()],
                'RawKey': list(result['all_probabilities'].keys())
            }).sort_values('Probability (%)', ascending=True)

            # Matplotlib horizontal bar plot
            fig, ax = plt.subplots(figsize=(7, 3.8))
            colors = ['#2e7d32' if 'Normal' in key else ('#e65100' if 'Breakage' in key else '#d32f2f') for key in prob_df['RawKey']]
            
            bars = ax.barh(prob_df['Category'], prob_df['Probability (%)'], color=colors, height=0.6)
            ax.set_xlabel('Confidence Probability (%)', fontsize=10, fontweight='bold')
            ax.set_xlim(0, 100)

            for bar in bars:
                width = bar.get_width()
                ax.text(width + 1.5, bar.get_y() + bar.get_height()/2, f'{width:.1f}%', 
                        va='center', ha='left', fontsize=9, fontweight='bold')

            sns.despine(top=True, right=True)
            plt.tight_layout()
            st.pyplot(fig)

# -------------------------- TAB 2: MODEL METRICS --------------------------
with tab2:
    st.subheader("📊 CarDamageRNb Model Benchmarks")
    
    st.markdown("""
    The **CarDamageRNb** model uses a **ResNet-50** backbone pre-trained on ImageNet with fine-tuned `layer4` 
    and a custom Dropout-Linear classifier head trained specifically for car damage prediction across 6 categories.
    """)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Test Accuracy", "83.0%", "CarDamageRNb")
    with m2:
        st.metric("Backbone", "ResNet-50", "Pre-trained ImageNet")
    with m3:
        st.metric("Fine-Tuned Layer", "layer4", "Unfrozen")
    with m4:
        st.metric("Classifier Head", "Dropout + Linear", "p=0.5")

    st.markdown("---")
    st.markdown("#### 6 Damage Classes Breakdown")

    metrics_data = {
        'Damage Class': ['F_Breakage', 'F_Crushed', 'F_Normal', 'R_Breakage', 'R_Crushed', 'R_Normal'],
        'Description': [
            'Front Breakage', 
            'Front Crushed', 
            'Front Normal (No Damage)', 
            'Rear Breakage', 
            'Rear Crushed', 
            'Rear Normal (No Damage)'
        ]
    }
    st.table(pd.DataFrame(metrics_data))
