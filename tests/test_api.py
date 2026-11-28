
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from main import app
from services import detector as detector_module

client = TestClient(app)


def create_test_image():
    """Genera una imagen PNG válida en memoria."""
    image = Image.new("RGB", (100, 100), color="white")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def mock_prediction(image_bytes, conf=0.50):
    """Simula una respuesta del detector."""
    return {
        "image_width": 100,
        "image_height": 100,
        "inference_ms": 10.5,
        "detections": [
            {
                "class_id": 0,
                "class_name": "Fire",
                "confidence": 0.92,
                "bbox": {
                    "x1": 10.0,
                    "y1": 20.0,
                    "x2": 60.0,
                    "y2": 80.0
                }
            }
        ]
    }


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["application"] == "Sylva AI"
    assert response.json()["status"] == "online"


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_predict_valid_image(monkeypatch):
    monkeypatch.setattr(
        detector_module.detector,
        "predict",
        mock_prediction
    )

    image = create_test_image()

    response = client.post(
        "/predict",
        files={
            "file": (
                "test.png",
                image,
                "image/png"
            )
        },
        data={"conf": "0.50"}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["filename"] == "test.png"
    assert result["image_width"] == 100
    assert result["image_height"] == 100
    assert len(result["detections"]) == 1
    assert result["detections"][0]["class_name"] == "Fire"


def test_predict_invalid_confidence():
    image = create_test_image()

    response = client.post(
        "/predict",
        files={
            "file": (
                "test.png",
                image,
                "image/png"
            )
        },
        data={"conf": "1.5"}
    )

    assert response.status_code == 400


def test_predict_invalid_format():
    response = client.post(
        "/predict",
        files={
            "file": (
                "test.txt",
                b"archivo de prueba",
                "text/plain"
            )
        },
        data={"conf": "0.50"}
    )

    assert response.status_code == 400


def test_predict_empty_file():
    response = client.post(
        "/predict",
        files={
            "file": (
                "empty.png",
                b"",
                "image/png"
            )
        },
        data={"conf": "0.50"}
    )

    assert response.status_code == 400


def test_predict_corrupt_image():
    response = client.post(
        "/predict",
        files={
            "file": (
                "corrupt.png",
                b"esto no es una imagen",
                "image/png"
            )
        },
        data={"conf": "0.50"}
    )

    assert response.status_code == 400
