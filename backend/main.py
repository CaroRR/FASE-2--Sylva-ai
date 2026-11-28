
import asyncio
from io import BytesIO

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError

from services.detector import detector


app = FastAPI(
    title="Sylva AI API",
    description="API de detección de fuego y humo mediante YOLOv8s",
    version="1.1.0"
)

# Control de concurrencia: una inferencia simultánea por proceso.
inference_semaphore = asyncio.Semaphore(1)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:5501",
        "http://localhost:5501"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.get("/")
def home():
    return {
        "application": "Sylva AI",
        "status": "online",
        "model": "YOLOv8s",
        "api_version": "1.1.0"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": detector.model is not None,
        "classes": detector.names,
        "max_concurrent_inferences": 1
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    conf: float = Form(0.50)
):
    if not 0 <= conf <= 1:
        raise HTTPException(
            status_code=400,
            detail="La confianza debe estar entre 0 y 1."
        )

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Formato no permitido. Utiliza JPG, PNG o WEBP."
        )

    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="El archivo está vacío."
            )

        if len(image_bytes) > 15 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="La imagen supera el límite de 15 MB."
            )

        image = Image.open(BytesIO(image_bytes))
        image.verify()

        # Esperar turno y ejecutar inferencia fuera del event loop.
        async with inference_semaphore:
            result = await run_in_threadpool(
                detector.predict,
                image_bytes=image_bytes,
                conf=conf
            )

        return {
            "filename": file.filename,
            **result
        }

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="No se pudo procesar la imagen."
        )

    finally:
        await file.close()
