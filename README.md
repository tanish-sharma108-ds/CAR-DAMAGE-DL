# 🚗 DamageLens — Deep Learning Car Damage Detection

[![Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://cardamagedl-bwdmpxvalzy2q3c79tix7t.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.95+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

**DamageLens** is an end-to-end Computer Vision platform powered by PyTorch and ResNet-50 (`CarDamageRNb`) designed to detect, classify, and evaluate the severity of car damage across 6 specific categories. It includes both a responsive **Streamlit Web Application** and a high-performance **FastAPI REST Service**.

🔗 **Live Web Application:** [cardamagedl-bwdmpxvalzy2q3c79tix7t.streamlit.app](https://cardamagedl-bwdmpxvalzy2q3c79tix7t.streamlit.app/)

---

## 📌 Table of Contents
- [Key Features](#-key-features)
- [Live Demo & Interface](#-live-demo--interface)
- [Model Architecture & Performance](#-model-architecture--performance)
- [Damage Classification Categories](#-damage-classification-categories)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Running the Streamlit Web App](#running-the-streamlit-web-app)
  - [Running the FastAPI Server](#running-the-fastapi-server)
- [API Endpoints Reference](#-api-endpoints-reference)
- [License](#-license)

---

## ✨ Key Features

- 🧠 **CarDamageRNb Model**: Fine-tuned ResNet-50 architecture achieving **83.0% Test Accuracy**.
- 🔍 **Multi-Category Damage Assessment**: Detects Front vs. Rear damage, distinguishes between Breakage and Crushed structural impact, and validates undamaged vehicle areas.
- ⚡ **Instant Inference & Probability Breakdown**: Generates full probability distributions and confidence scores in under 50 ms.
- 🎨 **Interactive Streamlit UI**: Includes built-in sample images, image file upload, and real-time visualization charts.
- 🚀 **Production-Ready FastAPI REST API**: Asynchronous prediction engine with standard JSON request/response schema and interactive OpenAPI Swagger documentation.

---

## 🌐 Live Demo & Interface

Access the live interactive application on Streamlit Cloud:  
👉 **[https://cardamagedl-bwdmpxvalzy2q3c79tix7t.streamlit.app/](https://cardamagedl-bwdmpxvalzy2q3c79tix7t.streamlit.app/)**

### UI Features:
1. **Interactive Image Inspector**: Upload custom car damage photos or test with pre-loaded demo images from `./sample_images/`.
2. **Real-Time Damage Alert**: Automatic status banner indicating **Damage Detected** (with severity level) or **No Damage Detected**.
3. **Horizontal Confidence Chart**: Seaborn & Matplotlib category-wise probability distribution plot.
4. **Model Performance Tab**: Detailed model architecture specifications and metrics breakdown.

---

## 🏗️ Model Architecture & Performance

The core prediction model **`CarDamageRNb`** is built on top of a deep residual convolutional network:

```
Input Image (224x224 RGB)
       │
       ▼
   ResNet-50 Backbone (Pre-trained on ImageNet)
   ├── Frozen Layers (Layer 1 - Layer 3)
   └── Unfrozen / Fine-Tuned (Layer 4)
       │
       ▼
   Custom Classifier Head
   ├── Dropout (p = 0.5)
   └── Linear FC (2048 ➡️ 6 Damage Classes)
       │
       ▼
   Softmax Activation ➡️ Probability Distribution
```

| Metric | Specification / Value |
| :--- | :--- |
| **Model Name** | `CarDamageRNb` |
| **Base Backbone** | ResNet-50 (ImageNet Pre-trained) |
| **Fine-Tuned Section** | `layer4` |
| **Classifier Head** | `nn.Sequential(Dropout(0.5), Linear(2048, 6))` |
| **Test Accuracy** | **83.0%** |
| **Input Shape** | 3 x 224 x 224 (Normalized with ImageNet statistics) |
| **Checkpoint File** | `final_saved_model.pth` (~94.4 MB) |

---

## 🏷️ Damage Classification Categories

The model categorizes input vehicle images into 6 distinct classes:

| Class Name | Human-Readable Label | Condition | Severity Level |
| :--- | :--- | :--- | :--- |
| `F_Breakage` | Front Breakage | Damaged (Front light/grille/bumper broken) | Medium / High |
| `F_Crushed` | Front Crushed | Damaged (Severe front-end collision impact) | High |
| `F_Normal` | Front Normal | No Damage (Front end in clean state) | None |
| `R_Breakage` | Rear Breakage | Damaged (Rear light/trunk/bumper broken) | Medium / High |
| `R_Crushed` | Rear Crushed | Damaged (Severe rear-end collision impact) | High |
| `R_Normal` | Rear Normal | No Damage (Rear end in clean state) | None |

---

## 📁 Repository Structure

```
CAR_DAMAGE_DL/
├── app.py                   # Streamlit interactive web application
├── main.py                  # FastAPI REST API service
├── model_utils.py           # PyTorch CarDamageRNb architecture & inference functions
├── final_saved_model.pth    # Trained PyTorch model state_dict (~94.4 MB)
├── requirements.txt         # Python package dependencies
├── README.md                # Project documentation
├── fine_tune.ipynb          # Model training & fine-tuning notebook
├── dam_pred.ipynb           # Model evaluation & experiment notebook
├── sample_images/           # Pre-loaded demo vehicle images for UI testing
└── dataset/                 # Dataset directory (git-ignored)
```

---

## 🚀 Getting Started

### Prerequisites

Ensure you have **Python 3.9+** and **Git** installed on your system.

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/tanish-sharma108-ds/CAR_DAMAGE_DL.git
   cd CAR_DAMAGE_DL
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate

   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

### Running the Streamlit Web App

Launch the local Streamlit web application:

```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

### Running the FastAPI Server

Start the asynchronous REST API server:

```bash
uvicorn main:app --reload --port 8000
```

- **API Base URL:** `http://localhost:8000`
- **Interactive Swagger Docs:** `http://localhost:8000/docs`
- **ReDoc Documentation:** `http://localhost:8000/redoc`

---

## 📡 API Endpoints Reference

### 1. Health Check
- **Endpoint:** `GET /health`
- **Response:**
  ```json
  {
    "status": "online",
    "model_name": "CarDamageRNb (ResNet-50)",
    "weights_loaded": true,
    "load_msg": "Successfully loaded weights from 'final_saved_model.pth'",
    "device": "cpu"
  }
  ```

### 2. Damage Prediction
- **Endpoint:** `POST /predict`
- **Body:** `multipart/form-data` with key `file` (Image `.jpg`, `.png`, `.jpeg`)
- **Response:**
  ```json
  {
    "success": true,
    "top_class": "F_Breakage",
    "top_label_human": "Front Breakage",
    "confidence": 0.942,
    "confidence_pct": "94.2%",
    "is_damaged": true,
    "severity": "High",
    "all_probabilities": {
      "F_Breakage": 0.942,
      "F_Crushed": 0.031,
      "F_Normal": 0.012,
      "R_Breakage": 0.008,
      "R_Crushed": 0.005,
      "R_Normal": 0.002
    },
    "inference_time_ms": 45.2
  }
  ```

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more details.
