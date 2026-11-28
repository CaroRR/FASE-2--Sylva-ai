
#!/usr/bin/env python3
"""
Sylva AI - Monitoring
Runs YOLO inference on images, videos or directories.
Logs performance, resource and detection metrics to MLflow.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import subprocess
import time

from datetime import datetime, timezone
from pathlib import Path

import cv2
import mlflow
import numpy as np
import psutil
import torch

from ultralytics import YOLO


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

def load_alert_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_inputs(source: Path):
    if source.is_file():
        if source.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS:
            return [source]

        raise ValueError(f"Formato no compatible: {source.suffix}")

    if source.is_dir():
        files = sorted(
            p for p in source.rglob("*")
            if p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS
        )

        if not files:
            raise ValueError(
                f"No se encontraron imágenes o videos en {source}"
            )

        return files

    raise FileNotFoundError(f"No existe la ruta de entrada: {source}")


# ---------------------------------------------------------
# FRAME PROCESSING
# ---------------------------------------------------------

def iter_frames(path: Path, max_frames: int):
    """Yield (frame_index, frame) from an image or video."""

    if path.suffix.lower() in IMAGE_EXTS:
        frame = cv2.imread(str(path))

        if frame is None:
            raise RuntimeError(f"No se pudo leer la imagen: {path}")

        yield 0, frame
        return

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {path}")

    idx = 0

    try:
        while idx < max_frames:
            ok, frame = cap.read()

            if not ok:
                break

            yield idx, frame
            idx += 1

    finally:
        cap.release()


def image_quality(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    return {
        "brightness_mean": float(np.mean(gray)),
        "contrast_std": float(np.std(gray)),
        "sharpness_laplacian_var": float(
            cv2.Laplacian(gray, cv2.CV_64F).var()
        ),
        "width": int(frame.shape[1]),
        "height": int(frame.shape[0]),
    }


# ---------------------------------------------------------
# GPU MONITORING
# ---------------------------------------------------------

def get_gpu_metrics():
    """
    Obtains GPU utilization and VRAM information
    using NVIDIA-SMI.
    """

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )

        values = result.stdout.strip().split(",")

        return {
            "gpu_utilization_pct": float(values[0].strip()),
            "gpu_memory_used_mb": float(values[1].strip()),
            "gpu_memory_total_mb": float(values[2].strip()),
        }

    except (
        subprocess.SubprocessError,
        ValueError,
        IndexError,
        FileNotFoundError,
    ):
        return None


# ---------------------------------------------------------
# RESOURCE MONITORING
# ---------------------------------------------------------

def collect_resource_metrics(process, gpu_metrics):
    """Collects CPU and RAM metrics for the current process."""

    return {
        "cpu_process_pct": float(process.cpu_percent(interval=None)),
        "ram_process_mb": float(
            process.memory_info().rss / (1024 * 1024)
        ),
        "ram_system_available_mb": float(
            psutil.virtual_memory().available / (1024 * 1024)
        ),
        **gpu_metrics,
    }


def calculate_resource_summary(samples):
    """Calculates average and maximum resource consumption."""

    if not samples:
        return {}

    def mean(key):
        return float(np.mean([sample[key] for sample in samples]))

    def maximum(key):
        return float(np.max([sample[key] for sample in samples]))

    return {
        "cpu_process_mean_pct": mean("cpu_process_pct"),
        "cpu_process_max_pct": maximum("cpu_process_pct"),

        "ram_process_mean_mb": mean("ram_process_mb"),
        "ram_process_max_mb": maximum("ram_process_mb"),

        "ram_system_available_mean_mb": mean(
            "ram_system_available_mb"
        ),

        "gpu_utilization_mean_pct": mean(
            "gpu_utilization_pct"
        ),
        "gpu_utilization_max_pct": maximum(
            "gpu_utilization_pct"
        ),

        "gpu_memory_used_mean_mb": mean(
            "gpu_memory_used_mb"
        ),
        "gpu_memory_used_max_mb": maximum(
            "gpu_memory_used_mb"
        ),

        "gpu_memory_total_mb": float(
            samples[-1]["gpu_memory_total_mb"]
        ),
    }


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Monitoreo operativo de Sylva AI con MLflow"
    )

    parser.add_argument(
        "--model",
        default="../models/best.pt",
        help="Ruta al modelo YOLO"
    )

    parser.add_argument(
        "--source",
        required=True,
        help="Imagen, video o directorio"
    )

    parser.add_argument(
        "--alerts",
        default="alerts.json",
        help="Configuración JSON de alertas"
    )

    parser.add_argument(
        "--tracking-uri",
        default="sqlite:///mlflow.db",
        help="URI de tracking MLflow"
    )

    parser.add_argument(
        "--experiment",
        default="Sylva-AI-Monitoring"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=300
    )

    parser.add_argument(
        "--run-name",
        default=None
    )

    parser.add_argument(
        "--camera-id",
        default="local_test",
        help="Identificador de la cámara o fuente de video"
    )

    parser.add_argument(
        "--model-version",
        default="best.pt",
        help="Identificador de la versión del modelo YOLO"
    )

    args = parser.parse_args()

    # -----------------------------------------------------
    # PATHS
    # -----------------------------------------------------

    here = Path(__file__).resolve().parent

    model_arg = Path(args.model).expanduser()

    if model_arg.is_absolute():
        model_path = model_arg.resolve()

    else:
        candidates = [
            (Path.cwd() / model_arg).resolve(),
            (here / model_arg).resolve(),
            (here.parent / model_arg).resolve(),
        ]

        model_path = next(
            (candidate for candidate in candidates if candidate.exists()),
            candidates[0],
        )

    source = Path(args.source).expanduser().resolve()

    alert_path = (
        here / args.alerts
    ).resolve() if not Path(args.alerts).is_absolute() else Path(args.alerts)

    output_dir = (
        here.parent / "monitoring_data" / "reports"
    ).resolve()

    output_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(
            f"No existe el modelo: {model_path}"
        )

    config = load_alert_config(alert_path)
    inputs = collect_inputs(source)

    # -----------------------------------------------------
    # LOGGING
    # -----------------------------------------------------

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler()],
    )

    logger = logging.getLogger("sylva-monitor")

    # -----------------------------------------------------
    # MLFLOW
    # -----------------------------------------------------

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    logger.info("Cargando modelo YOLO: %s", model_path)

    model = YOLO(str(model_path))

    logger.info("Clases del modelo: %s", model.names)

    # -----------------------------------------------------
    # INITIALIZE METRICS
    # -----------------------------------------------------

    records = []
    errors = []

    latencies = []
    steady_state_latencies = []
    all_confidences = []

    class_counts = {}

    frame_counter = 0

    start_all = time.perf_counter()

    # Resource monitoring
    process = psutil.Process()

    # Initialize CPU measurement
    process.cpu_percent(interval=None)

    resource_samples = []

    last_gpu_sample_time = 0.0

    # Initial GPU values
    gpu_metrics = {
        "gpu_utilization_pct": 0.0,
        "gpu_memory_used_mb": 0.0,
        "gpu_memory_total_mb": 0.0,
    }

    run_name = (
        args.run_name
        or f"monitor-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )

    # -----------------------------------------------------
    # START MLFLOW RUN
    # -----------------------------------------------------

    with mlflow.start_run(run_name=run_name):

        run_id = mlflow.active_run().info.run_id

        mlflow.log_params({
            "camera_id": args.camera_id,
            "model_version": args.model_version,
            "model_path": str(model_path),
            "source": str(source),
            "confidence_threshold": args.conf,
            "max_frames_per_video": args.max_frames,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "torch_version": str(torch.__version__),
            "opencv_version": cv2.__version__,
            "python_version": platform.python_version(),
            "psutil_version": psutil.__version__,
        })

        # -------------------------------------------------
        # PROCESS FILES AND FRAMES
        # -------------------------------------------------

        for file_path in inputs:

            try:
                for frame_idx, frame in iter_frames(
                    file_path,
                    args.max_frames
                ):

                    frame_counter += 1

                    quality = image_quality(frame)

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()

                    t0 = time.perf_counter()

                    result = model.predict(
                        frame,
                        conf=args.conf,
                        verbose=False
                    )[0]

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()

                    latency_ms = (
                        time.perf_counter() - t0
                    ) * 1000.0

                    latencies.append(latency_ms)

                    if frame_counter > 1:
                        steady_state_latencies.append(latency_ms)

                    # -------------------------------------
                    # RESOURCE SAMPLING
                    # -------------------------------------

                    cpu_pct = process.cpu_percent(interval=None)

                    ram_process_mb = (
                        process.memory_info().rss / (1024 * 1024)
                    )

                    ram_available_mb = (
                        psutil.virtual_memory().available / (1024 * 1024)
                    )

                    now = time.perf_counter()

                    # GPU sampling approximately once per second
                    if now - last_gpu_sample_time >= 1.0:

                        new_gpu_metrics = get_gpu_metrics()

                        if new_gpu_metrics is not None:
                            gpu_metrics = new_gpu_metrics

                        last_gpu_sample_time = now

                    resource_sample = {
                        "cpu_process_pct": cpu_pct,
                        "ram_process_mb": ram_process_mb,
                        "ram_system_available_mb": ram_available_mb,
                        **gpu_metrics,
                    }

                    resource_samples.append(resource_sample)

                    # -------------------------------------
                    # DETECTIONS
                    # -------------------------------------

                    detections = []

                    if result.boxes is not None and len(result.boxes) > 0:

                        for box in result.boxes:

                            cls_id = int(box.cls.item())
                            confidence = float(box.conf.item())

                            class_name = str(
                                model.names.get(cls_id, cls_id)
                            )

                            detections.append(
                                (class_name, confidence)
                            )

                            class_counts[class_name] = (
                                class_counts.get(class_name, 0) + 1
                            )

                            all_confidences.append(confidence)

                    # -------------------------------------
                    # FRAME RECORD
                    # -------------------------------------

                    records.append({
                        "timestamp_utc": datetime.now(
                            timezone.utc
                        ).isoformat(),

                        "run_id": run_id,
                        "camera_id": args.camera_id,
                        "model_version": args.model_version,

                        "file": str(file_path),
                        "frame_index": frame_idx,

                        "latency_ms": latency_ms,

                        "detections_total": len(detections),

                        "mean_confidence": (
                            float(np.mean([x[1] for x in detections]))
                            if detections else 0.0
                        ),

                        "classes_detected": "|".join(
                            x[0] for x in detections
                        ),

                        **quality,
                        **resource_sample,
                    })

            except Exception as exc:

                errors.append({
                    "file": str(file_path),
                    "error": repr(exc),
                })

                logger.exception(
                    "Error procesando %s",
                    file_path
                )

        # -------------------------------------------------
        # PERFORMANCE METRICS
        # -------------------------------------------------

        elapsed_s = max(
            time.perf_counter() - start_all,
            1e-9
        )

        successful_frames = len(records)

        mean_latency = (
            float(np.mean(latencies))
            if latencies else 0.0
        )

        p95_latency = (
            float(np.percentile(latencies, 95))
            if latencies else 0.0
        )

        first_inference_latency = (
            float(latencies[0])
            if latencies else 0.0
        )

        steady_state_mean_latency = (
            float(np.mean(steady_state_latencies))
            if steady_state_latencies else 0.0
        )

        steady_state_p95_latency = (
            float(np.percentile(steady_state_latencies, 95))
            if steady_state_latencies else 0.0
        )

        fps = successful_frames / elapsed_s

        mean_conf = (
            float(np.mean(all_confidences))
            if all_confidences else 0.0
        )

        detections_total = int(
            sum(class_counts.values())
        )

        # -------------------------------------------------
        # RESOURCE SUMMARY
        # -------------------------------------------------

        resource_metrics = calculate_resource_summary(
            resource_samples
        )

        # -------------------------------------------------
        # ALL METRICS
        # -------------------------------------------------

        metrics = {
            "frames_processed": successful_frames,
            "files_processed": len(inputs) - len(errors),
            "processing_errors": len(errors),

            "detections_total": detections_total,

            "mean_latency_ms": mean_latency,
            "p95_latency_ms": p95_latency,

            "first_inference_latency_ms": first_inference_latency,

            "steady_state_mean_latency_ms": steady_state_mean_latency,
            "steady_state_p95_latency_ms": steady_state_p95_latency,

            "throughput_fps": fps,

            "mean_detection_confidence": mean_conf,

            "detection_rate": (
                detections_total / successful_frames
                if successful_frames else 0.0
            ),

            "total_runtime_s": elapsed_s,

            **resource_metrics,
        }

        # -------------------------------------------------
        # LOG METRICS TO MLFLOW
        # -------------------------------------------------

        for key, value in metrics.items():
            mlflow.log_metric(key, float(value))

        for class_name, count in class_counts.items():

            safe_name = "".join(
                c if c.isalnum() else "_"
                for c in class_name.lower()
            )

            mlflow.log_metric(
                f"detections_{safe_name}",
                float(count)
            )

        # -------------------------------------------------
        # CSV ARTIFACT
        # -------------------------------------------------

        csv_path = output_dir / f"{run_name}_frames.csv"

        if records:

            with csv_path.open(
                "w",
                newline="",
                encoding="utf-8"
            ) as f:

                writer = csv.DictWriter(
                    f,
                    fieldnames=list(records[0].keys())
                )

                writer.writeheader()
                writer.writerows(records)

            mlflow.log_artifact(
                str(csv_path),
                artifact_path="reports"
            )

        # -------------------------------------------------
        # ERRORS JSON
        # -------------------------------------------------

        error_path = output_dir / f"{run_name}_errors.json"

        error_path.write_text(
            json.dumps(
                errors,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        mlflow.log_artifact(
            str(error_path),
            artifact_path="reports"
        )

        # -------------------------------------------------
        # ALERT EVALUATION
        # -------------------------------------------------

        alert_rules = config.get("thresholds", {})

        alerts = []

        checks = {
            "p95_latency_ms": metrics["p95_latency_ms"],
            "processing_errors": metrics["processing_errors"],
            "mean_detection_confidence": metrics[
                "mean_detection_confidence"
            ],
            "throughput_fps": metrics["throughput_fps"],
        }

        for metric_name, rule in alert_rules.items():

            if metric_name not in checks:
                continue

            value = checks[metric_name]

            op = rule.get("operator", ">")
            threshold = float(rule["value"])

            triggered = (
                value > threshold if op == ">" else
                value >= threshold if op == ">=" else
                value < threshold if op == "<" else
                value <= threshold
            )

            if triggered:

                alerts.append({
                    "metric": metric_name,
                    "observed": value,
                    "operator": op,
                    "threshold": threshold,
                    "severity": rule.get("severity", "warning"),
                    "message": rule.get(
                        "message",
                        f"Umbral excedido: {metric_name}"
                    ),
                })

        # -------------------------------------------------
        # ALERTS JSON
        # -------------------------------------------------

        alert_path_out = (
            output_dir / f"{run_name}_alerts.json"
        )

        alert_path_out.write_text(
            json.dumps(
                alerts,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        mlflow.log_artifact(
            str(alert_path_out),
            artifact_path="reports"
        )

        # -------------------------------------------------
        # FINAL LOGGING
        # -------------------------------------------------

        logger.info(
            "Métricas: %s",
            json.dumps(metrics, ensure_ascii=False)
        )

        logger.info(
            "Alertas activadas: %d",
            len(alerts)
        )

        for alert in alerts:

            logger.warning(
                "[%s] %s | observado=%s %s %s",

                alert["severity"].upper(),
                alert["message"],
                alert["observed"],
                alert["operator"],
                alert["threshold"],
            )

    # -----------------------------------------------------
    # FINAL OUTPUT
    # -----------------------------------------------------

    print(
        json.dumps(
            {
                "metrics": metrics,
                "class_counts": class_counts,
                "alerts": alerts,
                "errors": errors,
                "mlflow_tracking_uri": args.tracking_uri,
            },
            ensure_ascii=False,
            indent=2
        )
    )


if __name__ == "__main__":
    main()
