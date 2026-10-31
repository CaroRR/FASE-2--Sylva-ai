
from pathlib import Path
from time import perf_counter
from io import BytesIO

from PIL import Image
from ultralytics import YOLO


# Ruta del modelo entrenado
BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "best.pt"


class SylvaDetector:

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo: {MODEL_PATH}"
            )

        # Cargar el modelo una sola vez
        self.model = YOLO(str(MODEL_PATH))

        # Obtener nombres de las clases
        self.names = self.model.names

        print("Modelo Sylva AI cargado")
        print("Clases:", self.names)

    def predict(self, image_bytes: bytes, conf: float = 0.50):

        # Convertir bytes a imagen
        image = Image.open(BytesIO(image_bytes)).convert("RGB")

        image_width, image_height = image.size

        # Ejecutar inferencia y medir tiempo
        start_time = perf_counter()

        results = self.model.predict(
            source=image,
            conf=conf,
            imgsz=640,
            verbose=False
        )

        inference_ms = (perf_counter() - start_time) * 1000

        detections = []

        # Procesar las detecciones
        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls.item())
                confidence = float(box.conf.item())

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detections.append({
                    "class_id": class_id,
                    "class_name": self.names[class_id],
                    "confidence": round(confidence, 4),
                    "bbox": {
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2)
                    }
                })

        return {
            "image_width": image_width,
            "image_height": image_height,
            "inference_ms": round(inference_ms, 2),
            "detections": detections
        }


# Instancia única del detector
detector = SylvaDetector()
