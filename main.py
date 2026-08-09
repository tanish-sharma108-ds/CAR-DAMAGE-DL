import os
import time
import io
import torch
from PIL import Image
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict

import model_utils

# Global model state holder
model_state = {
    "model": None,
    "weights_loaded": False,
    "load_msg": "",
    "device": "cpu"
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads the CarDamageRNb model once on application startup"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights_path = "final_saved_model.pth"
    
    model, loaded_ok, load_msg = model_utils.load_car_damage_model(
        weights_path=weights_path, 
        device=device
    )
    
    model_state["model"] = model
    model_state["weights_loaded"] = loaded_ok
    model_state["load_msg"] = load_msg
    model_state["device"] = device
    
    print(f"FastAPI Server Started | Device: {device} | {load_msg}")
    yield
    print("FastAPI Server Shutting Down")


app = FastAPI(
    title="DamageLens — Car Damage  API",
    description="REST API service for Deep Learning Car Damage Detection (CarDamageRNb / ResNet-50)",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic Response Schemas
class PredictionResponse(BaseModel):
    success: bool = Field(True, example=True)
    top_class: str = Field(..., example="F_Breakage")
    top_label_human: str = Field(..., example="Front Breakage")
    confidence: float = Field(..., example=0.942)
    confidence_pct: str = Field(..., example="94.2%")
    is_damaged: bool = Field(..., example=True)
    severity: str = Field(..., example="High")
    all_probabilities: Dict[str, float] = Field(..., example={
        "F_Breakage": 0.942,
        "F_Crushed": 0.031,
        "F_Normal": 0.012,
        "R_Breakage": 0.008,
        "R_Crushed": 0.005,
        "R_Normal": 0.002
    })
    inference_time_ms: float = Field(..., example=45.2)


class HealthResponse(BaseModel):
    status: str = Field(..., example="online")
    model_name: str = Field("CarDamageRNb (ResNet-50)", example="CarDamageRNb (ResNet-50)")
    weights_loaded: bool = Field(..., example=True)
    load_msg: str = Field(..., example="Successfully loaded weights from 'final_saved_model.pth'")
    device: str = Field(..., example="cpu")


@app.get("/", tags=["General"])
async def root():
    """API Root Endpoint"""
    return {
        "message": "Welcome to DamageLens Car Damage AI REST API",
        "docs_url": "/docs",
        "health_check": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Healthcheck endpoint verifying model loading & GPU device state"""
    return HealthResponse(
        status="online" if model_state["model"] is not None else "degraded",
        model_name="CarDamageRNb (ResNet-50)",
        weights_loaded=model_state["weights_loaded"],
        load_msg=model_state["load_msg"],
        device=model_state["device"]
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict_damage(file: UploadFile = File(...)):
    """
    Accepts an uploaded image file (.png, .jpg, .jpeg) and predicts vehicle damage class.
    """
    if model_state["model"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not initialized yet."
        )

    # Validate content type
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must be a valid image (.jpg, .jpeg, .png)."
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid image format: {e}"
        )

    # Perform Inference
    t0 = time.time()
    result = model_utils.predict_car_damage(
        model=model_state["model"], 
        image_pil=image, 
        device=model_state["device"]
    )
    inference_time_ms = (time.time() - t0) * 1000

    return PredictionResponse(
        success=True,
        top_class=result["top_class"],
        top_label_human=result["top_label_human"],
        confidence=result["confidence"],
        confidence_pct=result["confidence_pct"],
        is_damaged=result["is_damaged"],
        severity=result["severity"],
        all_probabilities=result["all_probabilities"],
        inference_time_ms=round(inference_time_ms, 2)
    )
