# Sylva AI

**Sistema de detección de incendios forestales mediante visión artificial.**

Sylva AI es un prototipo de inteligencia artificial diseñado para identificar fuego y humo en imágenes mediante técnicas de visión artificial y detección de objetos.

El proyecto utiliza un modelo YOLOv8s entrenado para reconocer dos clases:

- `Fire`: fuego.
- `Smoke`: humo.

## Arquitectura

El sistema está compuesto por:

- **Frontend:** HTML, CSS y JavaScript.
- **Backend:** Python y FastAPI.
- **Modelo de IA:** YOLOv8s mediante Ultralytics.
- **Contenedores:** Docker y Docker Compose.
- **Servidor web:** Nginx.

## Estructura del proyecto

```text
sylva-ai/
├── backend/
│   ├── services/
│   │   └── detector.py
│   ├── Dockerfile
│   ├── main.py
│   └── requirements.txt
├── frontend/
│   ├── Dockerfile
│   ├── index.html
│   ├── app.js
│   └── styles.css
├── models/
│   └── best.pt
├── .dockerignore
├── .gitignore
├── docker-compose.yml
└── README.md
```

## Requisitos

- Docker.
- Docker Compose.

No es necesario instalar Python ni configurar un entorno Conda en el equipo anfitrión para ejecutar esta versión mediante Docker.

## Instalación y ejecución

Clonar el repositorio:

```bash
git clone URL_DEL_REPOSITORIO
cd sylva-ai
```

Construir las imágenes e iniciar los servicios:

```bash
docker compose up --build -d
```

## Acceso al sistema

| Servicio | Dirección |
|---|---|
| Aplicación web | http://localhost:5500 |
| API | http://localhost:8000 |
| Documentación API | http://localhost:8000/docs |

## Comandos útiles

Consultar el estado de los contenedores:

```bash
docker compose ps
```

Consultar los registros del backend:

```bash
docker compose logs backend
```

Detener los servicios:

```bash
docker compose down
```

## Estado del proyecto

**Versión:** 1.0.0

**Estado:** Prototipo funcional.

Esta versión permite cargar imágenes desde la interfaz web, enviarlas al backend y visualizar las detecciones generadas por el modelo.

La ejecución Docker actual utiliza inferencia en CPU.

## Alcance y consideraciones

Sylva AI es un prototipo en desarrollo. Sus resultados requieren validación adicional en condiciones reales de operación, incluyendo variaciones de iluminación, niebla, nubes y condiciones ambientales.

No debe considerarse un sistema certificado ni sustituir los protocolos oficiales de detección y respuesta ante incendios.

## Tecnologías

Python · YOLOv8 · Ultralytics · FastAPI · JavaScript · HTML · CSS · Docker · Nginx
