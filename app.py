import os
import tempfile
import requests

from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from deepface import DeepFace

app = FastAPI(
    title="Attendance Face Recognition API",
    description="Face Recognition API for Employee Attendance",
    version="1.0"
)

# Laravel online endpoint
LARAVEL_URL = os.getenv(
    "LARAVEL_URL",
    "https://ummiy-attendance-system.free.je/face-attendance"
)

# Location of employee face images
DATASET_PATH = Path(
    os.getenv("FACE_DATASET_PATH", "face_dataset")
)


@app.get("/")
def home():
    return {
        "message": "Attendance Face Recognition API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "online"
    }


@app.post("/recognize")
async def recognize_face(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image"
        )

    if not DATASET_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail="Face dataset folder not found"
        )

    temp_path = None

    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(
                status_code=400,
                detail="Empty image uploaded"
            )

        # Save uploaded camera image temporarily
        with tempfile.NamedTemporaryFile(
            suffix=".jpg",
            delete=False
        ) as temp_file:

            temp_file.write(image_data)
            temp_path = temp_file.name

        matched_employee = None
        best_distance = float("inf")

        # Search employee face dataset
        for employee_folder in DATASET_PATH.iterdir():

            if not employee_folder.is_dir():
                continue

            employee_id = employee_folder.name

            for face_image in employee_folder.iterdir():

                if face_image.suffix.lower() not in [
                    ".jpg", ".jpeg", ".png"
                ]:
                    continue

                try:
                    result = DeepFace.verify(
                        img1_path=temp_path,
                        img2_path=str(face_image),
                        model_name="VGG-Face",
                        detector_backend="opencv",
                        enforce_detection=True
                    )

                    distance = result.get("distance", 1)

                    if result.get("verified") and distance < best_distance:

                        best_distance = distance
                        matched_employee = employee_id

                except Exception:
                    continue

        if not matched_employee:
            return {
                "success": False,
                "message": "Face not recognized"
            }

        # Send recognized employee ID to Laravel
        response = requests.post(
            LARAVEL_URL,
            data={
                "employee_id": matched_employee
            },
            timeout=30
        )

        if response.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail="Laravel attendance request failed"
            )

        try:
            laravel_result = response.json()
        except ValueError:
            laravel_result = response.text

        return {
            "success": True,
            "employee_id": matched_employee,
            "distance": best_distance,
            "attendance": laravel_result
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
