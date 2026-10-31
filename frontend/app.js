
// ==========================================
// SYLVA AI - FRONTEND
// Integración con FastAPI + YOLOv8s
// ==========================================

// URL del backend
const API_URL = "http://127.0.0.1:8000";

// Navegación
const pages = ["dashboard", "analysis", "cameras", "history"];

const titles = {
    dashboard: "Panel de control",
    analysis: "Análisis de imágenes",
    cameras: "Monitoreo de cámaras",
    history: "Historial de eventos"
};

// Estado de la aplicación
let selectedFile = null;
let imageUrl = null;
let analyses = 0;

// Acceso a elementos HTML
const $ = id => document.getElementById(id);


// ==========================================
// 1. NAVEGACIÓN
// ==========================================

function navigate(name) {

    pages.forEach(page => {
        $(page).classList.toggle("active", page === name);
    });

    document.querySelectorAll(".nav").forEach(button => {
        button.classList.toggle(
            "active",
            button.dataset.page === name
        );
    });

    $("crumb").textContent = titles[name];

    window.scrollTo(0, 0);
}

document.querySelectorAll(".nav").forEach(button => {
    button.addEventListener("click", () => {
        navigate(button.dataset.page);
    });
});

$("newAnalysis").onclick = $("quickAnalysis").onclick = () => {
    navigate("analysis");
};


// ==========================================
// 2. NOTIFICACIONES
// ==========================================

function toast(message) {

    $("toast").textContent = message;
    $("toast").classList.add("show");

    setTimeout(() => {
        $("toast").classList.remove("show");
    }, 2600);
}


// ==========================================
// 3. CARGAR IMAGEN
// ==========================================

function loadFile(file) {

    if (!file) return;

    const allowedTypes = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ];

    if (!allowedTypes.includes(file.type)) {
        toast("Formato no válido. Usa JPG, PNG o WEBP.");
        return;
    }

    if (file.size > 15 * 1024 * 1024) {
        toast("La imagen supera el límite de 15 MB.");
        return;
    }

    if (imageUrl) {
        URL.revokeObjectURL(imageUrl);
    }

    selectedFile = file;

    imageUrl = URL.createObjectURL(file);

    $("dropzone").hidden = true;
    $("fileInfo").hidden = false;

    $("fileInfo").textContent =
        `${file.name} · ${(file.size / 1048576).toFixed(2)} MB`;

    $("analyze").disabled = false;
    $("clear").disabled = false;

    resetResults();

    toast("Imagen cargada correctamente.");
}


// Selección mediante explorador
$("file").addEventListener("change", event => {
    loadFile(event.target.files[0]);
});


// ==========================================
// 4. ARRASTRAR Y SOLTAR
// ==========================================

const dz = $("dropzone");

["dragenter", "dragover"].forEach(eventName => {

    dz.addEventListener(eventName, event => {

        event.preventDefault();

        dz.style.background = "#eff7f0";

    });

});

["dragleave", "drop"].forEach(eventName => {

    dz.addEventListener(eventName, event => {

        event.preventDefault();

        dz.style.background = "";

    });

});

dz.addEventListener("drop", event => {

    loadFile(event.dataTransfer.files[0]);

});


// ==========================================
// 5. RESTABLECER RESULTADOS
// ==========================================

function resetResults() {

    $("stage").innerHTML = `
        <b>▧</b>
        <strong>Imagen lista para analizar</strong>
        <p>Presiona Analizar imagen para ejecutar YOLOv8s.</p>
    `;

    $("legend").hidden = true;

    $("total").textContent = "0";

    $("detections").className = "empty";

    $("detections").textContent = "Aún no hay resultados.";

}


// ==========================================
// 6. LIMPIAR IMAGEN
// ==========================================

function clearImage() {

    if (imageUrl) {
        URL.revokeObjectURL(imageUrl);
    }

    selectedFile = null;
    imageUrl = null;

    $("file").value = "";

    $("fileInfo").hidden = true;

    $("dropzone").hidden = false;

    $("analyze").disabled = true;
    $("clear").disabled = true;

    resetResults();

}

$("clear").onclick = clearImage;


// ==========================================
// 7. CONTROL DE CONFIANZA
// ==========================================

$("confidence").textContent = $("range").value + "%";

$("range").oninput = () => {

    $("confidence").textContent =
        $("range").value + "%";

};


// ==========================================
// 8. DIBUJAR DETECCIONES REALES
// ==========================================

function drawDetections(data) {

    const stage = $("stage");

    stage.innerHTML = "";

    // Crear imagen
    const img = document.createElement("img");

    img.src = imageUrl;

    img.alt = "Imagen analizada por Sylva AI";

    stage.appendChild(img);

    img.onload = () => {

        const stageRect = stage.getBoundingClientRect();

        const imageRect = img.getBoundingClientRect();

        // Posición de la imagen dentro del escenario
        const offsetX = imageRect.left - stageRect.left;
        const offsetY = imageRect.top - stageRect.top;

        // Escalas entre imagen original y visualizada
        const scaleX = imageRect.width / data.image_width;
        const scaleY = imageRect.height / data.image_height;

        // Dibujar cada detección
        data.detections.forEach(detection => {

            const bbox = detection.bbox;

            const isFire = detection.class_name.toLowerCase() === "fire";

            const type = isFire ? "fire" : "smoke";

            const box = document.createElement("div");

            box.className = "box " + type;

            Object.assign(box.style, {

                left: (offsetX + bbox.x1 * scaleX) + "px",

                top: (offsetY + bbox.y1 * scaleY) + "px",

                width: ((bbox.x2 - bbox.x1) * scaleX) + "px",

                height: ((bbox.y2 - bbox.y1) * scaleY) + "px"

            });

            // Etiqueta
            const label = document.createElement("span");

            label.textContent =
                `${detection.class_name} ${(detection.confidence * 100).toFixed(1)}%`;

            box.appendChild(label);

            stage.appendChild(box);

        });

    };

}


// ==========================================
// 9. MOSTRAR RESULTADOS
// ==========================================

function displayResults(data) {

    const detections = data.detections;

    // Dibujar imagen y bounding boxes
    drawDetections(data);

    // Mostrar cantidad de detecciones
    $("total").textContent = detections.length;

    $("legend").hidden = false;

    $("detections").className = "";

    if (detections.length > 0) {

        $("detections").innerHTML = "";

        detections.forEach(detection => {

            const item = document.createElement("div");

            item.className = "detection";

            const name = document.createElement("span");

            name.textContent = detection.class_name;

            const confidence = document.createElement("b");

            confidence.textContent =
                (detection.confidence * 100).toFixed(1) + "%";

            item.appendChild(name);
            item.appendChild(confidence);

            $("detections").appendChild(item);

        });

    } else {

        $("detections").textContent =
            "No se encontraron detecciones por encima del umbral.";

    }

    // Actualizar indicadores
    analyses++;

    $("count").textContent = analyses;

    const hasFire = detections.some(
        detection => detection.class_name.toLowerCase() === "fire"
    );

    $("alerts").textContent = hasFire ? "1" : "0";

    toast(
        `Análisis terminado. Tiempo de inferencia: ${data.inference_ms} ms`
    );

}


// ==========================================
// 10. CONECTAR CON FASTAPI + YOLOv8s
// ==========================================

async function analyzeImage() {

    if (!selectedFile) {

        toast("Primero selecciona una imagen.");

        return;

    }

    const button = $("analyze");

    button.disabled = true;
    $("clear").disabled = true;

    button.textContent = "Analizando con YOLOv8s...";

    try {

        // Crear formulario para enviar la imagen
        const formData = new FormData();

        formData.append("file", selectedFile);

        // Obtener confianza seleccionada
        const confidence = Number($("range").value) / 100;

        formData.append("conf", confidence.toString());

        // Enviar imagen al backend
        const response = await fetch(`${API_URL}/predict`, {

            method: "POST",

            body: formData

        });

        // Procesar respuesta
        const data = await response.json();

        // Comprobar errores HTTP
        if (!response.ok) {

            throw new Error(
                data.detail || "Error al procesar la imagen."
            );

        }

        // Mostrar resultados reales
        displayResults(data);

        console.log("Respuesta de Sylva AI:", data);

    } catch (error) {

        console.error("Error de análisis:", error);

        toast("Error: " + error.message);

    } finally {

        button.disabled = false;

        button.textContent = "Analizar imagen →";

        $("clear").disabled = false;

    }

}


// Evento del botón
$("analyze").onclick = analyzeImage;


// ==========================================
// 11. INICIALIZACIÓN
// ==========================================

resetResults();
