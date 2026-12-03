import os
import tempfile
import requests

from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, UploadFile, File, HTTPException
from deepface import DeepFace


app = FastAPI(
    title="Attendance Face Recognition API",
    description="Face Recognition API connected to Supabase",
    version="2.0"
)


# =====================================
# SUPABASE CONFIGURATION
# =====================================

SUPABASE_URL = os.getenv(
    "SUPABASE_URL",
    "https://vcxmleyiflzwmhttvnhc.supabase.co"
).rstrip("/")

SUPABASE_SECRET_KEY = os.getenv("SUPABASE_SECRET_KEY")

BUCKET_NAME = "employee-faces"


# =====================================
# LARAVEL CONFIGURATION
# =====================================

LARAVEL_URL = os.getenv(
    "LARAVEL_URL",
    "https://ummiy-attendance-system.free.je/face-attendance"
)

FACE_API_TOKEN = os.getenv("FACE_API_TOKEN")


# =====================================
# SUPABASE HEADERS
# =====================================

def supabase_headers():

    if not SUPABASE_SECRET_KEY:
        raise HTTPException(
            status_code=500,
            detail="Supabase secret key is not configured"
        )

    return {
        "apikey": SUPABASE_SECRET_KEY,
        "Content-Type": "application/json"
    }


# =====================================
# LIST EMPLOYEE FOLDERS AND PHOTOS
# =====================================

def list_supabase_objects(prefix=""):

    url = (
        f"{SUPABASE_URL}/storage/v1/object/list/"
        f"{BUCKET_NAME}"
    )

    all_objects = []
    offset = 0

    while True:

        response = requests.post(
            url,
            headers=supabase_headers(),
            json={
                "prefix": prefix,
                "limit": 1000,
                "offset": offset,
                "sortBy": {
                    "column": "name",
                    "order": "asc"
                }
            },
            timeout=30
        )

        if response.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail="Unable to list employee photos from Supabase"
            )

        objects = response.json()

        all_objects.extend(objects)

        if len(objects) < 1000:
            break

        offset += 1000

    return all_objects


# =====================================
# DOWNLOAD EMPLOYEE PHOTO
# =====================================

def download_supabase_photo(file_path):

    encoded_path = quote(file_path, safe="/")

    url = (
        f"{SUPABASE_URL}/storage/v1/object/authenticated/"
        f"{BUCKET_NAME}/{encoded_path}"
    )

    response = requests.get(
        url,
        headers=supabase_headers(),
        timeout=30
    )

    if response.status_code != 200:
        return None

    return response.content


# =====================================
# GET ALL EMPLOYEE FACE PHOTOS
# =====================================

def get_employee_photos():

    employee_folders = list_supabase_objects("")

    photos = []

    for folder in employee_folders:

        employee_id = folder.get("name")

        # Only process folders
        if folder.get("id") is not None:
            continue

        if not employee_id:
            continue

        employee_files = list_supabase_objects(
            employee_id
        )

        for file in employee_files:

            filename = file.get("name", "")

            extension = Path(filename).suffix.lower()

            if extension not in [".jpg", ".jpeg", ".png"]:
                continue

            file_path = f"{employee_id}/{filename}"

            photos.append({
                "employee_id": employee_id,
                "file_path": file_path
            })

    return photos


# =====================================
# HOME
# =====================================

@app.get("/")
def home():

    return {
        "message": "Attendance Face Recognition API is running",
        "storage": "Supabase",
        "status": "online"
    }


# =====================================
# HEALTH CHECK
# =====================================

@app.get("/health")
def health():

    return {
        "status": "online",
        "storage": "Supabase"
    }


# =====================================
# FACE RECOGNITION
# =====================================

@app.post("/recognize")
async def recognize_face(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):

        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image"
        )

    image_data = await file.read()

    if not image_data:

        raise HTTPException(
            status_code=400,
            detail="Empty image uploaded"
        )

    temp_camera_path = None

    matched_employee = None
    best_distance = float("inf")

    try:

        # Save camera image temporarily
        with tempfile.NamedTemporaryFile(
            suffix=".jpg",
            delete=False
        ) as temp_file:

            temp_file.write(image_data)
            temp_camera_path = temp_file.name

        # Get employee photos from Supabase
        employee_photos = get_employee_photos()

        if not employee_photos:

            raise HTTPException(
                status_code=404,
                detail="No employee face photos found in Supabase"
            )

        # Compare camera image with employee photos
        for employee_photo in employee_photos:

            employee_id = employee_photo["employee_id"]

            file_path = employee_photo["file_path"]

            photo_data = download_supabase_photo(file_path)

            if not photo_data:
                continue

            temp_employee_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    suffix=Path(file_path).suffix,
                    delete=False
                ) as employee_file:

                    employee_file.write(photo_data)

                    temp_employee_path = employee_file.name

                result = DeepFace.verify(
                    img1_path=temp_camera_path,
                    img2_path=temp_employee_path,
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

            finally:

                if temp_employee_path and os.path.exists(temp_employee_path):

                    os.remove(temp_employee_path)

        # Face not recognized
        if not matched_employee:

            return {
                "success": False,
                "message": "Face not recognized"
            }

        # Send recognized employee to Laravel
        headers = {}

        if FACE_API_TOKEN:
            headers["X-FACE-API-TOKEN"] = FACE_API_TOKEN

        response = requests.post(
            LARAVEL_URL,
            data={
                "employee_id": matched_employee
            },
            headers=headers,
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

        if temp_camera_path and os.path.exists(temp_camera_path):

            os.remove(temp_camera_path)
