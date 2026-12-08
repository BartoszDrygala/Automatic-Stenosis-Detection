import { detectStenosis } from "./api.js";

const fileInput = document.getElementById("fileInput");
const dropArea = document.getElementById("dropArea");
const runButton = document.getElementById("runButton");
const resetButton = document.getElementById("resetButton");
const statusElement = document.getElementById("status");

let activeRequest = null;
let selectedFile = null;
let inputPreviewUrl = null;

function setStatus(message, type = "") {
    statusElement.textContent = message;
    statusElement.className = "status " + type;
}

function selectFile(file) {
    if (!file) return;

    if (file.type !== "image/png" && !file.name.toLowerCase().endsWith(".png")) {
        setStatus("Please select a PNG vessel mask.", "error");
        return;
    }

    if (!file.size || file.size > 10 * 1024 * 1024) {
        setStatus("Choose a non-empty PNG up to 10 MiB.", "error");
        return;
    }
    activeRequest?.abort();
    activeRequest = null;
    selectedFile = file;
    runButton.disabled = false;

    document.getElementById("filename").textContent = file.name;

    if (inputPreviewUrl) {
        URL.revokeObjectURL(inputPreviewUrl);
    }

    inputPreviewUrl = URL.createObjectURL(file);

    const preview = document.getElementById("inputPreview");
    preview.src = inputPreviewUrl;
    preview.hidden = false;

    document.getElementById("inputPlaceholder").hidden = true;

    document.getElementById("resultsSection").hidden = true;

    setStatus("Image selected. Ready to run detection.");
}

dropArea.addEventListener("click", event => {
    if (event.target !== fileInput) fileInput.click();
});

dropArea.addEventListener("keydown", event => {
    if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        fileInput.click();
    }
});

fileInput.addEventListener("change", event => {
    selectFile(event.target.files[0]);
});

dropArea.addEventListener("dragover", event => {
    event.preventDefault();
    dropArea.classList.add("dragover");
});

dropArea.addEventListener("dragleave", () => {
    dropArea.classList.remove("dragover");
});

dropArea.addEventListener("drop", event => {
    event.preventDefault();
    dropArea.classList.remove("dragover");
    selectFile(event.dataTransfer.files[0]);
});

runButton.addEventListener("click", async () => {
    if (!selectedFile) return;

    const request = new AbortController();
    activeRequest = request;
    runButton.disabled = true;
    setStatus("Running detection...");

    try {
        const data = await detectStenosis(selectedFile, request.signal);
        if (activeRequest !== request) return;
        displayResults(data);
        setStatus("Detection completed.", "success");
    } catch (error) {
        if (activeRequest === request) setStatus(error.message, "error");
    } finally {
        if (activeRequest === request) {
            activeRequest = null;
            runButton.disabled = false;
        }
    }
});

function displayResults(data) {
    document.getElementById("resultsSection").hidden = false;

    document.getElementById("detectionCount").textContent =
        data.detection_count;

    document.getElementById("imageDimensions").textContent =
        `${data.image_width} × ${data.image_height}`;

    document.getElementById("resultFilename").textContent =
        data.filename;

    const outputImage = document.getElementById("outputImage");
    outputImage.src = data.visualization;
    outputImage.hidden = false;

    document.getElementById("outputPlaceholder").hidden = true;

    const tbody = document.getElementById("detectionsBody");
    tbody.replaceChildren();

    const table = document.getElementById("detectionsTable");
    const noDetections = document.getElementById("noDetections");

    if (data.detections.length === 0) {
        table.hidden = true;
        noDetections.hidden = false;
        return;
    }

    noDetections.hidden = true;
    table.hidden = false;

    for (const detection of data.detections) {
        const row = document.createElement("tr");

        const idCell = document.createElement("td");
        idCell.textContent = detection.id;

        const severityCell = document.createElement("td");
        severityCell.textContent =
            `${(detection.severity * 100).toFixed(1)}%`;

        const contourCell = document.createElement("td");
        contourCell.textContent = detection.contour.length;

        row.append(idCell, severityCell, contourCell);
        tbody.appendChild(row);
    }
}

resetButton.addEventListener("click", () => {
    activeRequest?.abort();
    activeRequest = null;
    selectedFile = null;
    fileInput.value = "";
    runButton.disabled = true;

    if (inputPreviewUrl) {
        URL.revokeObjectURL(inputPreviewUrl);
        inputPreviewUrl = null;
    }

    document.getElementById("filename").textContent = "No file selected";
    document.getElementById("inputPreview").hidden = true;
    document.getElementById("inputPlaceholder").hidden = false;
    document.getElementById("outputImage").hidden = true;
    document.getElementById("outputPlaceholder").hidden = false;
    document.getElementById("resultsSection").hidden = true;

    setStatus("Select a segmentation mask to begin.");
});
