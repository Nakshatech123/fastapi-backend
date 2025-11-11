from fastapi import FastAPI, HTTPException, Depends, status, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from datetime import datetime
import json
import os
import shutil
import psycopg2
from auth import router as auth_router
from inference import router as inference_router
from auth_utils import get_current_user
from database import get_connection  # assumes a PostgreSQL get_connection setup

# Import point cloud router
try:
    from point_cloud_api import router as point_cloud_router
    POINT_CLOUD_ENABLED = True
except ImportError:
    POINT_CLOUD_ENABLED = False
    print("Point cloud module not available. Install dependencies: pip install numpy laspy scipy")

app = FastAPI()

# CORS settings
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static file serving
app.mount("/static", StaticFiles(directory="static"), name="static")

# Routers
app.include_router(auth_router, prefix="/auth")
app.include_router(inference_router, prefix="/video")

# Point cloud router (if available)
if POINT_CLOUD_ENABLED:
    app.include_router(point_cloud_router, prefix="/api/pointcloud", tags=["Point Cloud Classification"])

# ----------------------------- MODELS -----------------------------
class ProfileData(BaseModel):
    firstName: Optional[str] = None
    lastName: Optional[str] = None
    phone: Optional[str] = None
    organization: Optional[str] = None
    bio: Optional[str] = None
    location: Optional[str] = None
    timezone: Optional[str] = "UTC"

class SettingsData(BaseModel):
    twoFactorEnabled: Optional[bool] = False
    emailNotifications: Optional[bool] = True
    processingComplete: Optional[bool] = True
    weeklyReports: Optional[bool] = False
    systemUpdates: Optional[bool] = True
    defaultQuality: Optional[str] = "high"
    autoProcess: Optional[bool] = True
    saveOriginal: Optional[bool] = True
    compressionLevel: Optional[str] = "medium"
    outputFormat: Optional[str] = "mp4"
    dataRetention: Optional[str] = "90days"
    shareAnalytics: Optional[bool] = False

class PasswordChange(BaseModel):
    currentPassword: str
    newPassword: str

class ModelData(BaseModel):
    name: str
    description: str
    category: str
    detectionClasses: str = ""

# ------------------------ ENDPOINTS -------------------------
@app.get("/")
def root():
    return {"message": "Backend is running correctly"}

@app.get("/api/user-stats")
def get_user_stats(current_user: str = Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM videos WHERE email = %s", (current_user,))
            video_count = cur.fetchone()[0] or 0

            cur.execute("SELECT created_at FROM users WHERE email = %s", (current_user,))
            created_at_row = cur.fetchone()
            created_at = created_at_row[0] if created_at_row else "N/A"

    return {
        "totalVideos": video_count,
        "totalProcessingTime": "0h 0m",
        "accountCreated": created_at,
        "lastLogin": "Today"
    }

@app.get("/api/profile")
def get_profile(current_user: str = Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT profile_data FROM users WHERE email = %s", (current_user,))
            row = cur.fetchone()
            return json.loads(row[0]) if row and row[0] else {}

@app.put("/api/profile")
def update_profile(profile_data: ProfileData, current_user: str = Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE users SET profile_data = %s WHERE email = %s", (json.dumps(profile_data.dict()), current_user))
            conn.commit()
    return {"status": "success", "message": "Profile updated successfully"}

@app.get("/api/settings")
def get_settings(current_user: str = Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT settings_data FROM users WHERE email = %s", (current_user,))
            row = cur.fetchone()
            return json.loads(row[0]) if row and row[0] else SettingsData().dict()

@app.put("/api/settings")
def update_settings(settings_data: SettingsData, current_user: str = Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE users SET settings_data = %s WHERE email = %s", (json.dumps(settings_data.dict()), current_user))
            conn.commit()
    return {"status": "success", "message": "Settings updated successfully"}

@app.post("/api/change-password")
def change_password(password_data: PasswordChange, current_user: str = Depends(get_current_user)):
    from passlib.hash import bcrypt
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT password FROM users WHERE email = %s", (current_user,))
            row = cur.fetchone()
            if not row or not bcrypt.verify(password_data.currentPassword, row[0]):
                raise HTTPException(status_code=400, detail="Current password is incorrect")
            new_hashed_password = bcrypt.hash(password_data.newPassword)
            cur.execute("UPDATE users SET password = %s WHERE email = %s", (new_hashed_password, current_user))
            conn.commit()
    return {"status": "success", "message": "Password changed successfully"}

@app.delete("/api/clear-user-data")
def clear_user_data(current_user: str = Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM videos WHERE email = %s", (current_user,))
            conn.commit()
    return {"status": "success", "message": "All user data cleared successfully"}

@app.get("/api/models")
def get_models(current_user: str = Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, name, description, category, project_type, detection_classes, model_file, created_at FROM models ORDER BY created_at DESC")
            rows = cur.fetchall()
            return [
                {
                    "id": row[0],
                    "name": row[1],
                    "description": row[2],
                    "category": row[3],
                    "project_type": row[4],
                    "detection_classes": row[5],
                    "model_file": row[6],
                    "created_at": row[7],
                } for row in rows
            ]

@app.get("/api/available-models")
def get_available_models(current_user: str = Depends(get_current_user)):
    models_dir = "models"
    return sorted([f for f in os.listdir(models_dir) if f.endswith(".pt")]) if os.path.exists(models_dir) else []

@app.post("/api/models")
def add_model(model_data: ModelData, current_user: str = Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("INSERT INTO models (name, description, category, detection_classes, created_by) VALUES (%s, %s, %s, %s, %s) RETURNING id", 
                        (model_data.name, model_data.description, model_data.category, model_data.detectionClasses, current_user))
            model_id = cur.fetchone()[0]
            conn.commit()
    return {"status": "success", "message": "Model added successfully", "id": model_id}

@app.delete("/api/models/{model_id}")
def delete_model(model_id: int, current_user: str = Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT model_file FROM models WHERE id = %s", (model_id,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Model not found")
            if row[0]:
                model_path = os.path.join("models", row[0])
                if os.path.exists(model_path):
                    os.remove(model_path)
            cur.execute("DELETE FROM models WHERE id = %s", (model_id,))
            conn.commit()
    return {"status": "success", "message": "Model deleted successfully"}

@app.post("/api/models/{model_id}/upload")
def upload_model_file(model_id: int, model_file: UploadFile = File(...), current_user: str = Depends(get_current_user)):
    if not model_file.filename.endswith(".pt"):
        raise HTTPException(status_code=400, detail="Only .pt files are allowed")

    model_filename = f"model_{model_id}_{model_file.filename}"
    model_path = os.path.join("models", model_filename)
    os.makedirs("models", exist_ok=True)
    with open(model_path, "wb") as f:
        shutil.copyfileobj(model_file.file, f)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE models SET model_file = %s WHERE id = %s", (model_filename, model_id))
            conn.commit()

    return {"status": "success", "message": "Model file uploaded successfully"}



