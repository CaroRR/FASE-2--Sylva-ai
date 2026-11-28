# Sylva AI - starter de monitoreo

## Contenido
- `monitoring/monitor.py`: ejecuta inferencia YOLO sobre imágenes/videos/directorios y registra métricas y artefactos en MLflow.
- `monitoring/alerts.json`: umbrales iniciales editables.
- `monitoring/requirements.txt`: dependencias Python.

## Instalación (dentro del entorno conda de Sylva)
```bash
pip install -r monitoring/requirements.txt
```

## Ejemplo de ejecución desde la raíz del proyecto Sylva
```bash
python monitoring/monitor.py --model models/best.pt --source ruta/a/video.mp4
```

Para analizar un directorio:
```bash
python monitoring/monitor.py --model models/best.pt --source ruta/a/dataset
```

## Interfaz de MLflow
En otra terminal, desde la raíz del proyecto:
```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```
Abrir `http://127.0.0.1:5000`.

## Importante
Los umbrales incluidos son valores iniciales de demostración y deben calibrarse con mediciones reales del equipo/cámaras. La confianza de detección no equivale a precisión. Para medir precision, recall y mAP se requiere un conjunto etiquetado de referencia.
