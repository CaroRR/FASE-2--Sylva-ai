# 🌲 Sylva AI
### Sistema inteligente de detección de incendios forestales mediante visión artificial

**Sylva AI** es un sistema de inteligencia artificial desarrollado para identificar fuego y humo mediante técnicas de visión artificial y detección de objetos. Su objetivo es contribuir a la detección temprana de posibles incendios forestales mediante el análisis automatizado de imágenes.

El proyecto utiliza un modelo **YOLOv8s** entrenado para detectar dos clases: fuego (*Fire*) y humo (*Smoke*). Integra una aplicación web, una API para procesamiento de imágenes y herramientas de monitoreo para evaluar el rendimiento del modelo.

---

## 🚀 Características principales

- **Detección de fuego y humo:** identificación de objetos mediante un modelo YOLOv8s.
- **Procesamiento de imágenes:** carga de imágenes desde una interfaz web.
- **API REST:** comunicación entre frontend y backend mediante FastAPI.
- **Visualización de resultados:** presentación de detecciones y sus correspondientes bounding boxes.
- **Contenerización:** despliegue de los servicios mediante Docker y Docker Compose.
- **Monitoreo MLOps:** seguimiento experimental del rendimiento del modelo mediante MLflow.
- **Observabilidad:** registro de métricas de latencia, throughput y errores de procesamiento.
- **Dashboard interactivo:** visualización de indicadores de rendimiento mediante Streamlit.

## 🧠 Modelo de inteligencia artificial

Sylva AI utiliza **YOLOv8s (You Only Look Once)**, una arquitectura de detección de objetos que permite identificar fuego y humo en imágenes.

El modelo fue entrenado mediante un conjunto de datos especializado en incendios forestales y configurado para reconocer las siguientes clases:

| Clase | Descripción |
|---|---|
| `Fire` | Detección de fuego. |
| `Smoke` | Detección de humo. |

**Tecnología de entrenamiento:**
- Arquitectura: YOLOv8s.
- Framework: Ultralytics.
- Framework de aprendizaje profundo: PyTorch.
- Clases de detección: Fire y Smoke.

## 📊 Evaluación del modelo

El rendimiento del modelo se evalúa mediante métricas estándar de detección de objetos:

| Métrica | Descripción |
|---|---|
| Precision | Proporción de detecciones positivas que son correctas. |
| Recall | Capacidad del modelo para identificar los objetos existentes. |
| mAP@50 | Precisión media con un umbral IoU de 0.50. |
| mAP@50-95 | Precisión media evaluada en diferentes umbrales IoU. |

Estas métricas permiten analizar el comportamiento del modelo y evaluar su capacidad de detección de fuego y humo.

> Los resultados cuantitativos se documentarán con base en las evaluaciones experimentales del modelo.

## 🏗️ Arquitectura del sistema

Sylva AI está compuesto por diferentes módulos que permiten integrar el modelo de inteligencia artificial con una aplicación web y herramientas de monitoreo.

| Componente | Tecnología | Función |
|---|---|---|
| Frontend | HTML, CSS, JavaScript | Interfaz de usuario. |
| Backend | Python, FastAPI | Gestión de solicitudes y procesamiento. |
| Modelo IA | YOLOv8s, Ultralytics | Detección de fuego y humo. |
| Deep Learning | PyTorch | Ejecución del modelo. |
| Contenedores | Docker, Docker Compose | Despliegue de servicios. |
| Servidor web | Nginx | Servicio de la interfaz web. |
| Experiment Tracking | MLflow | Registro de experimentos y métricas. |
| Dashboard | Streamlit, Plotly | Visualización del monitoreo. |

## 📈 Monitoreo y MLOps

Como parte del desarrollo de Sylva AI, se implementó un módulo experimental de monitoreo para evaluar el comportamiento del modelo durante el procesamiento de videos e imágenes.

Se utiliza **MLflow** para registrar ejecuciones, parámetros y métricas de rendimiento, facilitando el seguimiento de los experimentos.

### Métricas de monitoreo

| Métrica | Descripción |
|---|---|
| Frames Processed | Cantidad de fotogramas procesados. |
| Detections Total | Número total de detecciones realizadas. |
| Mean Latency | Latencia promedio de inferencia. |
| P95 Latency | Percentil 95 de latencia. |
| Throughput (FPS) | Velocidad de procesamiento de fotogramas. |
| Processing Errors | Errores registrados durante el procesamiento. |
| Mean Detection Confidence | Confianza promedio de las detecciones. |

### Herramientas de monitoreo

- **MLflow Tracking:** registro de experimentos, parámetros y métricas.
- **Streamlit:** dashboard interactivo para supervisar el rendimiento.
- **Plotly:** generación de gráficas interactivas.
- **Sistema de alertas:** configuración de umbrales para identificar condiciones de rendimiento fuera de los valores establecidos.

El objetivo de este módulo es incorporar prácticas de observabilidad y seguimiento del rendimiento durante el ciclo de vida del modelo.

## 📁 Estructura del proyecto

```text
sylva-ai/
├── backend/
│   ├── services/
│   │   └── detector.py
│   ├── Dockerfile
│   ├── main.py
│   └── requirements.txt
│
├── frontend/
│   ├── Dockerfile
│   ├── index.html
│   ├── app.js
│   └── styles.css
│
├── models/
│   └── best.pt
│
├── monitoring/
│   ├── monitor.py
│   ├── dashboard.py
│   └── requirements.txt
│
├── reports/
│
├── .dockerignore
├── .gitignore
├── docker-compose.yml
└── README.md
```

## ⚙️ Requisitos

Para ejecutar la aplicación mediante Docker se requiere:

- Docker.
- Docker Compose.

No es necesario instalar Python ni configurar un entorno Conda en el equipo anfitrión para ejecutar la versión contenerizada.

## 💻 Instalación y ejecución

### 1. Clonar el repositorio

```bash
git clone URL_DEL_REPOSITORIO
cd sylva-ai
```

### 2. Construir las imágenes e iniciar los servicios

```bash
docker compose up --build -d
```

### 3. Verificar los contenedores

```bash
docker compose ps
```

## 🌐 Acceso al sistema

Una vez iniciados los servicios, la aplicación estará disponible en las siguientes direcciones:

| Servicio | Dirección |
|---|---|
| Aplicación web | http://localhost:5500 |
| API REST | http://localhost:8000 |
| Documentación API | http://localhost:8000/docs |

## 🛠️ Comandos útiles

Consultar el estado de los contenedores:

```bash
docker compose ps
```

Consultar los registros del backend:

```bash
docker compose logs -f backend
```

Detener los servicios:

```bash
docker compose down
```

## 🔬 Estado del proyecto

**Versión:** 1.0.0

**Estado:** Prototipo funcional en desarrollo.

La versión actual permite:

- Cargar imágenes desde la interfaz web.
- Enviar imágenes al backend mediante una API REST.
- Ejecutar inferencias utilizando el modelo YOLOv8s.
- Visualizar las detecciones generadas por el modelo.

El módulo de monitoreo MLOps permite realizar evaluaciones experimentales del rendimiento mediante procesamiento de videos, registro de métricas en MLflow y visualización mediante un dashboard.

**Consideración de despliegue:** la ejecución Docker actual de la aplicación utiliza inferencia en CPU.

## 🗺️ Roadmap

Las siguientes etapas contemplan la evolución del proyecto hacia un sistema de detección y monitoreo más completo:

- [x] Desarrollo del modelo de detección de fuego y humo.
- [x] Implementación del backend con FastAPI.
- [x] Desarrollo de la interfaz web.
- [x] Contenerización mediante Docker.
- [x] Implementación experimental de monitoreo con MLflow.
- [x] Desarrollo de dashboard de métricas con Streamlit.
- [ ] Integración de procesamiento de video en tiempo real.
- [ ] Integración con cámaras de videovigilancia CCTV.
- [ ] Soporte para múltiples cámaras simultáneas.
- [ ] Incorporación de georreferenciación de detecciones.
- [ ] Estimación de coordenadas de posibles focos de incendio.
- [ ] Optimización para despliegues con aceleración GPU.
- [ ] Validación en escenarios reales de operación.

## ⚠️ Alcance y consideraciones

Sylva AI es un prototipo de investigación y desarrollo. Su desempeño requiere validación adicional en condiciones reales de operación.

Factores como iluminación, distancia, resolución de cámara, niebla, nubes, polvo y condiciones ambientales pueden afectar la precisión de las detecciones.

El sistema no constituye una solución certificada de seguridad ni sustituye los mecanismos oficiales de vigilancia, detección y respuesta ante incendios forestales.

## 🧰 Tecnologías utilizadas

**Inteligencia Artificial:** Python · YOLOv8 · Ultralytics · PyTorch

**Backend:** FastAPI · Python

**Frontend:** HTML · CSS · JavaScript

**Infraestructura:** Docker · Docker Compose · Nginx

**MLOps y monitoreo:** MLflow · Streamlit · Plotly · Pandas

---

**Sylva AI**  
*Computer Vision · Artificial Intelligence · MLOps*
