
import json

import streamlit as st
import mlflow
import pandas as pd
import plotly.express as px

from mlflow.tracking import MlflowClient
from pathlib import Path


# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================

st.set_page_config(
    page_title="Sylva AI | MLOps Monitoring",
    page_icon="🌲",
    layout="wide"
)

st.title("🌲 Sylva AI")
st.subheader("MLOps Monitoring Dashboard")

st.caption(
    "Monitoreo histórico del rendimiento, detecciones, "
    "calidad de imagen y estado operativo del modelo."
)


# ============================================================
# 2. CONFIGURACIÓN DE RUTAS Y MLFLOW
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MLFLOW_DB = PROJECT_DIR / "mlflow.db"

ALERT_CONFIG_PATH = PROJECT_DIR / "monitoring" / "alerts.json"

mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB}")

client = MlflowClient()

EXPERIMENT_NAME = "Sylva-AI-Monitoring"


# ============================================================
# 3. FUNCIONES DE RECUPERACIÓN DE DATOS
# ============================================================

@st.cache_data(ttl=30)
def load_experiment_runs():

    experiment = client.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        return pd.DataFrame()

    return mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"]
    )


@st.cache_data(ttl=30)
def load_alert_config():

    with open(
        ALERT_CONFIG_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


@st.cache_data(ttl=30)
def load_frame_reports(run_ids):

    tracking_client = MlflowClient()

    frames_list = []

    for run_id in run_ids:

        artifacts = tracking_client.list_artifacts(
            run_id,
            "reports"
        )

        csv_artifacts = [
            artifact
            for artifact in artifacts
            if artifact.path.endswith("_frames.csv")
        ]

        for artifact in csv_artifacts:

            local_path = tracking_client.download_artifacts(
                run_id,
                artifact.path
            )

            frame_df = pd.read_csv(local_path)

            frame_df["run_label"] = run_id[:8]

            frames_list.append(frame_df)

    if not frames_list:
        return pd.DataFrame()

    return pd.concat(
        frames_list,
        ignore_index=True
    )


@st.cache_data(ttl=30)
def load_alert_reports(run_ids):

    tracking_client = MlflowClient()

    alert_records = []

    for run_id in run_ids:

        run_info = tracking_client.get_run(run_id)

        camera_id = run_info.data.params.get(
            "camera_id",
            "N/D"
        )

        model_version = run_info.data.params.get(
            "model_version",
            "N/D"
        )

        artifacts = tracking_client.list_artifacts(
            run_id,
            "reports"
        )

        json_artifacts = [
            artifact
            for artifact in artifacts
            if artifact.path.endswith("_alerts.json")
        ]

        if not json_artifacts:

            alert_records.append({
                "run_id": run_id[:8],
                "camera_id": camera_id,
                "model_version": model_version,
                "status": "Sin reporte de alertas",
                "severity": "N/D",
                "metric": "N/D",
                "value": None,
                "message": "No se encontró el archivo de alertas."
            })

            continue

        for artifact in json_artifacts:

            local_path = tracking_client.download_artifacts(
                run_id,
                artifact.path
            )

            with open(
                local_path,
                "r",
                encoding="utf-8"
            ) as file:

                alerts = json.load(file)

            if not alerts:

                alert_records.append({
                    "run_id": run_id[:8],
                    "camera_id": camera_id,
                    "model_version": model_version,
                    "status": "Sin alertas registradas",
                    "severity": "OK",
                    "metric": "N/D",
                    "value": None,
                    "message": "La ejecución no registró alertas."
                })

            else:

                for alert in alerts:

                    alert_records.append({
                        "run_id": run_id[:8],
                        "camera_id": camera_id,
                        "model_version": model_version,
                        "status": "Alerta registrada",
                        "severity": alert.get(
                            "severity",
                            "N/D"
                        ),
                        "metric": alert.get(
                            "metric",
                            alert.get("name", "N/D")
                        ),
                        
                        "value": alert.get("observed", alert.get("value")),
                        "message": alert.get(
                            "message",
                            "Sin descripción"
                        )
                    })

    return pd.DataFrame(alert_records)


# ============================================================
# 4. FUNCIONES AUXILIARES
# ============================================================

def get_metric(df, metric_name):

    column = f"metrics.{metric_name}"

    if column not in df.columns:

        return pd.Series(
            float("nan"),
            index=df.index
        )

    return pd.to_numeric(
        df[column],
        errors="coerce"
    )


def format_operator(operator):

    operators = {
        ">": "Mayor que",
        ">=": "Mayor o igual que",
        "<": "Menor que",
        "<=": "Menor o igual que",
        "==": "Igual a"
    }

    return operators.get(operator, operator)


def format_threshold(metric, value):

    if metric == "p95_latency_ms":
        return f"{value:g} ms"

    if metric == "throughput_fps":
        return f"{value:g} FPS"

    return f"{value:g}"


def evaluate_slo_budget(
    df,
    metric_name,
    rule,
    allowed_violations,
    window_size=30
):
    """
    Evalúa el cumplimiento de un SLO sobre las últimas
    ejecuciones registradas en MLflow.

    Los incumplimientos se determinan utilizando las
    condiciones configuradas en monitoring/alerts.json.
    """

    if df.empty or not rule:

        return {
            "evaluated": 0,
            "violations": 0,
            "allowed": allowed_violations,
            "window": window_size,
            "status": "Sin datos"
        }

    # Ordenar las ejecuciones de la más reciente a la más antigua
    if "start_time" in df.columns:

        window_df = (
            df.sort_values(
                "start_time",
                ascending=False
            )
            .head(window_size)
        )

    else:

        window_df = df.head(window_size)

    # Obtener los valores de la métrica
    values = get_metric(
        window_df,
        metric_name
    ).dropna()

    operator = rule["operator"]
    threshold = float(rule["value"])

    violations = 0

    # Evaluar cada ejecución
    for value in values:

        if operator == ">" and value > threshold:
            violations += 1

        elif operator == ">=" and value >= threshold:
            violations += 1

        elif operator == "<" and value < threshold:
            violations += 1

        elif operator == "<=" and value <= threshold:
            violations += 1

        elif operator == "==" and value == threshold:
            violations += 1

    evaluated = len(values)

    # Determinar el estado del presupuesto
    if violations > allowed_violations:

        status = "Presupuesto agotado"

    elif evaluated < window_size:

        status = "Muestra incompleta"

    else:

        status = "Dentro del objetivo"

    return {
        "evaluated": evaluated,
        "violations": violations,
        "allowed": allowed_violations,
        "window": window_size,
        "status": status
    }


# ============================================================
# 5. CARGA DEL DASHBOARD
# ============================================================

try:

    # --------------------------------------------------------
    # 5.1 CONFIGURACIÓN DE ALERTAS
    # --------------------------------------------------------

    st.write("## Configuración de alertas")

    alert_config = load_alert_config()

    thresholds = alert_config.get(
        "thresholds",
        {}
    )

    threshold_records = []

    for metric, rule in thresholds.items():

        threshold_records.append({

            "Métrica": metric,

            "Condición": format_operator(
                rule["operator"]
            ),

            "Umbral": format_threshold(
                metric,
                rule["value"]
            ),

            "Severidad": rule["severity"].upper(),

            "Descripción": rule.get(
                "message",
                ""
            )
        })

    thresholds_df = pd.DataFrame(
        threshold_records
    )

    st.dataframe(
        thresholds_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Los umbrales se leen directamente de monitoring/alerts.json."
    )


    # --------------------------------------------------------
    # 5.2 RECUPERAR EJECUCIONES DE MLFLOW
    # --------------------------------------------------------

    runs_df = load_experiment_runs()

    if runs_df.empty:

        st.warning(
            "No se encontraron ejecuciones en MLflow."
        )

    else:

        st.success(
            f"Conexión con MLflow correcta. "
            f"{len(runs_df)} ejecuciones encontradas."
        )


        # ====================================================
        # 6. FILTROS DE MONITOREO
        # ====================================================

        st.write("## Filtros de monitoreo")

        col_filter1, col_filter2 = st.columns(2)

        with col_filter1:

            cameras = ["Todas"]

            if "params.camera_id" in runs_df.columns:

                cameras += sorted(
                    runs_df["params.camera_id"]
                    .dropna()
                    .unique()
                    .tolist()
                )

            selected_camera = st.selectbox(
                "Seleccionar cámara",
                cameras
            )

        with col_filter2:

            models = ["Todas"]

            if "params.model_version" in runs_df.columns:

                models += sorted(
                    runs_df["params.model_version"]
                    .dropna()
                    .unique()
                    .tolist()
                )

            selected_model = st.selectbox(
                "Versión del modelo",
                models
            )


        # Aplicar filtros

        filtered_df = runs_df.copy()

        if selected_camera != "Todas":

            filtered_df = filtered_df[
                filtered_df["params.camera_id"] == selected_camera
            ]

        if selected_model != "Todas":

            filtered_df = filtered_df[
                filtered_df["params.model_version"] == selected_model
            ]


        # ====================================================
        # 7. SLO Y PRESUPUESTOS DE ERROR
        # ====================================================

        st.divider()

        st.write("## SLO y presupuestos de error")

        st.caption(
            "Evaluación de los objetivos de servicio sobre las "
            "últimas 30 ejecuciones registradas en MLflow."
        )

        WINDOW_SIZE = 30

        # Presupuesto máximo de incumplimientos por ventana
        slo_definitions = [

            {
                "metric": "p95_latency_ms",
                "name": "Latencia p95",
                "target": "≤ 1000 ms",
                "allowed": 1
            },

            {
                "metric": "throughput_fps",
                "name": "Throughput",
                "target": "≥ 1 FPS",
                "allowed": 1
            },

            {
                "metric": "processing_errors",
                "name": "Errores de procesamiento",
                "target": "= 0",
                "allowed": 0
            }
        ]

        slo_records = []
        slo_results = []

        for slo in slo_definitions:

            metric_name = slo["metric"]

            rule = thresholds.get(metric_name)

            if rule is None:

                slo_records.append({

                    "Indicador": slo["name"],
                    "Objetivo": slo["target"],
                    "Ejecuciones evaluadas": "N/D",
                    "Incumplimientos": "N/D",
                    "Presupuesto permitido": "N/D",
                    "Estado": "Sin configuración"

                })

                continue

            result = evaluate_slo_budget(

                filtered_df,

                metric_name,

                rule,

                slo["allowed"],

                WINDOW_SIZE

            )
            slo_results.append({
                 "name": slo["name"],
                   "result": result
                   })

            slo_records.append({

                "Indicador": slo["name"],

                "Objetivo": slo["target"],

                "Ejecuciones evaluadas": (
                    f"{result['evaluated']}/{WINDOW_SIZE}"
                ),

                "Incumplimientos": result["violations"],

                "Presupuesto permitido": (
                    f"{result['allowed']} de {WINDOW_SIZE}"
                ),

                "Estado": result["status"]

            })

        slo_df = pd.DataFrame(slo_records)

        st.dataframe(
            slo_df,
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # 7.1 CONSUMO DE PRESUPUESTOS DE ERROR
        # ----------------------------------------------------

        st.write("### Consumo de presupuestos de error")

        budget_columns = st.columns(3)

        for index, item in enumerate(slo_results):

            result = item["result"]

            violations = result["violations"]
            allowed = result["allowed"]

            with budget_columns[index]:

                st.write(f"**{item['name']}**")

                st.metric(
                    "Incumplimientos observados",
                    f"{violations} / {allowed}"
                )

                if allowed > 0:

                    consumed = min(
                        violations / allowed,
                        1.0
                    )

                    remaining = max(
                        allowed - violations,
                        0
                    )

                    st.progress(consumed)

                    st.caption(
                        f"Presupuesto disponible: {remaining} "
                        f"de {allowed}"
                    )

                else:

                    if violations == 0:

                        st.success(
                            "Sin errores. No existe margen "
                            "de incumplimiento permitido."
                        )

                    else:

                        st.error(
                            "Se registraron incumplimientos "
                            "sin presupuesto permitido."
                        )

                if result["status"] == "Muestra incompleta":

                    st.caption(
                        "Consumo observado en una muestra parcial."
                    )

                elif result["status"] == "Presupuesto agotado":

                    st.error("Presupuesto de error agotado.")

                elif result["status"] == "Dentro del objetivo":

                    st.success("Presupuesto dentro del objetivo.")



        # ----------------------------------------------------
        # 7.1 PROGRESO DE LA VENTANA DE EVALUACIÓN
        # ----------------------------------------------------

        st.write("### Progreso de la ventana de evaluación")

        # Contar las ejecuciones disponibles después de filtros
        total_runs = min(
            len(filtered_df),
            WINDOW_SIZE
        )

        progress = total_runs / WINDOW_SIZE

        st.progress(progress)

        st.caption(
            f"Se están considerando {total_runs} de "
            f"{WINDOW_SIZE} ejecuciones disponibles para "
            "la ventana de evaluación."
        )

        if total_runs < WINDOW_SIZE:

            st.info(
                f"Muestra incompleta: se necesitan "
                f"{WINDOW_SIZE - total_runs} ejecuciones "
                "adicionales para completar la ventana."
            )

        else:

            st.success(
                "Se cuenta con una ventana completa de "
                "30 ejecuciones para evaluar los presupuestos."
            )


        # ====================================================
        # 8. INDICADORES PRINCIPALES
        # ====================================================

        st.divider()

        st.write("## Indicadores principales")

        if filtered_df.empty:

            st.warning(
                "No hay ejecuciones para los filtros seleccionados."
            )

        else:

            frames = get_metric(
                filtered_df,
                "frames_processed"
            ).fillna(0).sum()

            detections = get_metric(
                filtered_df,
                "detections_total"
            ).fillna(0).sum()

            p95 = get_metric(
                filtered_df,
                "p95_latency_ms"
            ).mean()

            errors = get_metric(
                filtered_df,
                "processing_errors"
            ).fillna(0).sum()

            kpi1, kpi2, kpi3, kpi4 = st.columns(4)

            kpi1.metric(
                "Cuadros procesados",
                f"{frames:,.0f}"
            )

            kpi2.metric(
                "Detecciones totales",
                f"{detections:,.0f}"
            )

            kpi3.metric(
                "Latencia p95 promedio",
                f"{p95:.2f} ms" if pd.notna(p95) else "N/D"
            )

            kpi4.metric(
                "Errores de procesamiento",
                f"{errors:,.0f}"
            )

                # ====================================================
        # 9. MONITOREO DE RECURSOS COMPUTACIONALES
        # ====================================================

        st.divider()

        st.write("## Monitoreo de recursos computacionales")

        st.caption(
            "Consumo de CPU, memoria RAM, GPU y memoria de video "
            "registrado durante cada ejecución del monitor."
        )

        resource_metrics = [
            "cpu_process_mean_pct",
            "cpu_process_max_pct",
            "ram_process_mean_mb",
            "ram_process_max_mb",
            "gpu_utilization_mean_pct",
            "gpu_utilization_max_pct",
            "gpu_memory_used_mean_mb",
            "gpu_memory_used_max_mb",
            "gpu_memory_total_mb"
        ]

        resource_df = filtered_df[["run_id"]].copy()

        resource_df["Ejecución"] = (
            resource_df["run_id"].str[:8]
        )

        for metric in resource_metrics:
            resource_df[metric] = get_metric(
                filtered_df,
                metric
            )

        resource_df["VRAM promedio (%)"] = (
            resource_df["gpu_memory_used_mean_mb"]
            / resource_df["gpu_memory_total_mb"]
            * 100
        )

        resource_df["VRAM máxima (%)"] = (
            resource_df["gpu_memory_used_max_mb"]
            / resource_df["gpu_memory_total_mb"]
            * 100
        )

        # ----------------------------------------------------
        # 9.1 INDICADORES DE RECURSOS
        # ----------------------------------------------------

        cpu_mean = resource_df[
            "cpu_process_mean_pct"
        ].mean()

        ram_mean = resource_df[
            "ram_process_mean_mb"
        ].mean()

        gpu_mean = resource_df[
            "gpu_utilization_mean_pct"
        ].mean()

        vram_mean = resource_df[
            "gpu_memory_used_mean_mb"
        ].mean()

        total_vram = resource_df[
            "gpu_memory_total_mb"
        ].dropna()

        kpi_cpu, kpi_ram, kpi_gpu, kpi_vram = st.columns(4)

        kpi_cpu.metric(
            "CPU promedio",
            f"{cpu_mean:.2f} %" if pd.notna(cpu_mean) else "N/D"
        )

        kpi_ram.metric(
            "RAM promedio",
            f"{ram_mean:.2f} MB" if pd.notna(ram_mean) else "N/D"
        )

        kpi_gpu.metric(
            "GPU promedio",
            f"{gpu_mean:.2f} %" if pd.notna(gpu_mean) else "N/D"
        )

        kpi_vram.metric(
            "VRAM promedio",
            f"{vram_mean:.2f} MB" if pd.notna(vram_mean) else "N/D"
        )

        if not total_vram.empty:
            st.caption(
                f"Memoria total de GPU detectada: "
                f"{total_vram.iloc[0]:,.0f} MB"
            )

        # ----------------------------------------------------
        # 9.2 GRÁFICOS DE RECURSOS
        # ----------------------------------------------------

        resource_col1, resource_col2 = st.columns(2)

        with resource_col1:

            cpu_chart_df = resource_df.melt(
                id_vars=["Ejecución"],
                value_vars=[
                    "cpu_process_mean_pct",
                    "cpu_process_max_pct"
                ],
                var_name="Indicador",
                value_name="Utilización (%)"
            )

            cpu_chart_df["Indicador"] = (
                cpu_chart_df["Indicador"].map({
                    "cpu_process_mean_pct": "Promedio",
                    "cpu_process_max_pct": "Máximo"
                })
            )

            cpu_chart_df = cpu_chart_df.dropna(
                subset=["Utilización (%)"]
            )

            st.write("### Utilización de CPU")

            if not cpu_chart_df.empty:

                fig_cpu = px.bar(
                    cpu_chart_df,
                    x="Ejecución",
                    y="Utilización (%)",
                    color="Indicador",
                    barmode="group",
                    title="CPU por ejecución"
                )

                st.plotly_chart(
                    fig_cpu,
                    use_container_width=True
                )

            else:
                st.info("No hay métricas de CPU disponibles.")

        with resource_col2:

            ram_chart_df = resource_df.melt(
                id_vars=["Ejecución"],
                value_vars=[
                    "ram_process_mean_mb",
                    "ram_process_max_mb"
                ],
                var_name="Indicador",
                value_name="Memoria RAM (MB)"
            )

            ram_chart_df["Indicador"] = (
                ram_chart_df["Indicador"].map({
                    "ram_process_mean_mb": "Promedio",
                    "ram_process_max_mb": "Máximo"
                })
            )

            ram_chart_df = ram_chart_df.dropna(
                subset=["Memoria RAM (MB)"]
            )

            st.write("### Consumo de memoria RAM")

            if not ram_chart_df.empty:

                fig_ram = px.bar(
                    ram_chart_df,
                    x="Ejecución",
                    y="Memoria RAM (MB)",
                    color="Indicador",
                    barmode="group",
                    title="RAM por ejecución"
                )

                st.plotly_chart(
                    fig_ram,
                    use_container_width=True
                )

            else:
                st.info("No hay métricas de RAM disponibles.")

        resource_col3, resource_col4 = st.columns(2)

        with resource_col3:

            gpu_chart_df = resource_df.melt(
                id_vars=["Ejecución"],
                value_vars=[
                    "gpu_utilization_mean_pct",
                    "gpu_utilization_max_pct"
                ],
                var_name="Indicador",
                value_name="Utilización (%)"
            )

            gpu_chart_df["Indicador"] = (
                gpu_chart_df["Indicador"].map({
                    "gpu_utilization_mean_pct": "Promedio",
                    "gpu_utilization_max_pct": "Máximo"
                })
            )

            gpu_chart_df = gpu_chart_df.dropna(
                subset=["Utilización (%)"]
            )

            st.write("### Utilización de GPU")

            if not gpu_chart_df.empty:

                fig_gpu = px.bar(
                    gpu_chart_df,
                    x="Ejecución",
                    y="Utilización (%)",
                    color="Indicador",
                    barmode="group",
                    title="GPU por ejecución"
                )

                st.plotly_chart(
                    fig_gpu,
                    use_container_width=True
                )

            else:
                st.info("No hay métricas de GPU disponibles.")

        with resource_col4:

            vram_chart_df = resource_df.melt(
                id_vars=["Ejecución"],
                value_vars=[
                    "VRAM promedio (%)",
                    "VRAM máxima (%)"
                ],
                var_name="Indicador",
                value_name="Memoria VRAM (%)"
            )

            vram_chart_df = vram_chart_df.dropna(
                subset=["Memoria VRAM (%)"]
            )

            st.write("### Consumo de memoria VRAM")

            if not vram_chart_df.empty:

                fig_vram = px.bar(
                    vram_chart_df,
                    x="Ejecución",
                    y="Memoria VRAM (%)",
                    color="Indicador",
                    barmode="group",
                    title="VRAM utilizada por ejecución"
                )

                st.plotly_chart(
                    fig_vram,
                    use_container_width=True
                )

            else:
                st.info("No hay métricas de VRAM disponibles.")

        # ----------------------------------------------------
        # 9.3 TABLA DE RECURSOS
        # ----------------------------------------------------

        st.write("### Detalle de consumo de recursos")

        resource_table = resource_df.rename(columns={
            "cpu_process_mean_pct": "CPU promedio (%)",
            "cpu_process_max_pct": "CPU máximo (%)",
            "ram_process_mean_mb": "RAM promedio (MB)",
            "ram_process_max_mb": "RAM máximo (MB)",
            "gpu_utilization_mean_pct": "GPU promedio (%)",
            "gpu_utilization_max_pct": "GPU máximo (%)",
            "gpu_memory_used_mean_mb": "VRAM promedio (MB)",
            "gpu_memory_used_max_mb": "VRAM máxima (MB)",
            "gpu_memory_total_mb": "VRAM total (MB)"
        })

        resource_columns = [
            "Ejecución",
            "CPU promedio (%)",
            "CPU máximo (%)",
            "RAM promedio (MB)",
            "RAM máximo (MB)",
            "GPU promedio (%)",
            "GPU máximo (%)",
            "VRAM promedio (MB)",
            "VRAM máxima (MB)",
            "VRAM total (MB)"
        ]

        st.dataframe(
            resource_table[resource_columns],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Las métricas de GPU se obtienen mediante muestreos "
            "periódicos de nvidia-smi durante el procesamiento. "
            "Sus promedios y máximos son aproximaciones."
        )


        # ====================================================
        # 9. MÉTRICAS DE MONITOREO
        # ====================================================

        st.divider()

        st.write("## Métricas de monitoreo")

        st.caption(
            "Valores registrados por cada ejecución del monitor."
        )

        monitoring_metrics = [

            ("p95_latency_ms", "Latencia p95 (ms)"),

            ("processing_errors", "Errores de procesamiento"),

            ("throughput_fps", "Throughput (FPS)"),

            ("mean_latency_ms", "Latencia media (ms)"),

            ("first_inference_latency_ms", "Primera inferencia (ms)"),

            ("steady_state_mean_latency_ms", "Latencia estable media (ms)"),

            ("steady_state_p95_latency_ms", "Latencia estable p95 (ms)"),

            ("detections_total", "Detecciones totales"),

            ("detections_fire", "Detecciones de fuego"),

            ("detections_smoke", "Detecciones de humo"),

            ("mean_detection_confidence", "Confianza media"),

            ("detection_rate", "Detecciones por cuadro"),

            ("total_runtime_s", "Tiempo total (s)")

        ]

        metric_records = []

        for _, run in filtered_df.iterrows():

            record = {

                "Ejecución": run["run_id"][:8],

                "Cámara": run.get(
                    "params.camera_id",
                    "N/D"
                ),

                "Versión": run.get(
                    "params.model_version",
                    "N/D"
                )

            }

            for metric, label in monitoring_metrics:

                value = run.get(
                    f"metrics.{metric}",
                    None
                )

                record[label] = value

            metric_records.append(record)

        metrics_table = pd.DataFrame(
            metric_records
        )

        st.dataframe(
            metrics_table,
            use_container_width=True,
            hide_index=True
        )


        # ====================================================
        # 10. ESTADO DE LAS ALERTAS REGISTRADAS
        # ====================================================

        st.divider()

        st.write("## Estado de las alertas")

        selected_run_ids = tuple(
            filtered_df["run_id"].tolist()
        )

        alert_history = load_alert_reports(
            selected_run_ids
        )

        if alert_history.empty:

            st.info(
                "No hay reportes de alertas disponibles."
            )

        else:

            recorded_alerts = alert_history[
                alert_history["status"] == "Alerta registrada"
            ]

            if recorded_alerts.empty:

                st.success(
                    "No se registraron alertas en las ejecuciones seleccionadas."
                )

            else:

                critical_count = (
                    recorded_alerts["severity"]
                    .str.lower()
                    .eq("critical")
                    .sum()
                )

                warning_count = (
                    recorded_alerts["severity"]
                    .str.lower()
                    .eq("warning")
                    .sum()
                )

                alert_col1, alert_col2 = st.columns(2)

                alert_col1.metric(
                    "Alertas críticas",
                    int(critical_count)
                )

                alert_col2.metric(
                    "Advertencias",
                    int(warning_count)
                )

            st.write("### Historial de alertas")

            st.dataframe(
                alert_history,
                use_container_width=True,
                hide_index=True
            )


        # ====================================================
        # 11. RECUPERACIÓN DE DATOS POR CUADRO
        # ====================================================

        st.divider()

        st.write("## Análisis de rendimiento")

        try:

            frames_df = load_frame_reports(
                selected_run_ids
            )

        except Exception as error:

            frames_df = pd.DataFrame()

            st.warning(
                f"No fue posible recuperar los reportes CSV: {error}"
            )


        # ====================================================
        # 12. LATENCIA POR CUADRO
        # ====================================================

        st.write("### Evolución de latencia por cuadro")

        if not frames_df.empty:

            latency_fig = px.line(

                frames_df,

                x="frame_index",

                y="latency_ms",

                color="run_label",

                hover_data=[

                    "camera_id",

                    "model_version",

                    "detections_total"

                ],

                labels={

                    "frame_index": "Índice del cuadro",

                    "latency_ms": "Latencia (ms)",

                    "run_label": "Ejecución"

                },

                title="Latencia de inferencia por cuadro"

            )

            latency_fig.update_layout(
                hovermode="x unified"
            )

            st.plotly_chart(
                latency_fig,
                use_container_width=True
            )

        else:

            st.info(
                "No hay datos de cuadros disponibles."
            )


        # ====================================================
        # 13. THROUGHPUT POR EJECUCIÓN
        # ====================================================

        st.write("### Rendimiento de procesamiento")

        fps_df = filtered_df[
            ["run_id"]
        ].copy()

        fps_df["camera_id"] = filtered_df.get(
            "params.camera_id",
            "N/D"
        )

        fps_df["model_version"] = filtered_df.get(
            "params.model_version",
            "N/D"
        )

        fps_df["throughput_fps"] = get_metric(
            filtered_df,
            "throughput_fps"
        )

        fps_df["run_label"] = (
            fps_df["run_id"].str[:8]
        )

        fps_df = fps_df.dropna(
            subset=["throughput_fps"]
        )

        if not fps_df.empty:

            fps_fig = px.bar(

                fps_df,

                x="run_label",

                y="throughput_fps",

                color="camera_id",

                hover_data=[
                    "model_version"
                ],

                labels={

                    "run_label": "Ejecución",

                    "throughput_fps": "FPS",

                    "camera_id": "Cámara"

                },

                title="FPS registrados por ejecución"

            )

            # Mostrar el umbral configurado

            fps_threshold = thresholds.get(
                "throughput_fps"
            )

            if fps_threshold:

                fps_fig.add_hline(

                    y=fps_threshold["value"],

                    line_dash="dash",

                    line_color="red",

                    annotation_text="Umbral mínimo"

                )

            st.plotly_chart(
                fps_fig,
                use_container_width=True
            )

        else:

            st.info(
                "No hay métricas FPS disponibles."
            )


        # ====================================================
        # 14. DETECCIONES POR CUADRO
        # ====================================================

        st.write("### Evolución de detecciones")

        if not frames_df.empty:

            detection_fig = px.line(

                frames_df,

                x="frame_index",

                y="detections_total",

                color="run_label",

                hover_data=[

                    "camera_id",

                    "model_version",

                    "mean_confidence",

                    "classes_detected"

                ],

                labels={

                    "frame_index": "Índice del cuadro",

                    "detections_total": "Detecciones",

                    "run_label": "Ejecución"

                },

                title="Detecciones identificadas por cuadro"

            )

            detection_fig.update_layout(
                hovermode="x unified"
            )

            st.plotly_chart(
                detection_fig,
                use_container_width=True
            )

        else:

            st.info(
                "No hay datos de detecciones disponibles."
            )


        # ====================================================
        # 15. HISTORIAL DE EJECUCIONES
        # ====================================================

        st.divider()

        st.write("## Historial de ejecuciones")

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# 16. MANEJO DE EXCEPCIONES
# ============================================================

except Exception as error:

    st.error(
        f"Error al consultar MLflow: {error}"
    )
