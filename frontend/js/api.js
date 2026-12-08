export async function detectStenosis(file, signal) {
    const body = new FormData();
    body.append("file", file);

    const response = await fetch("/api/v1/detections", {
        method: "POST",
        body,
        signal
    });

    const data = await response.json().catch(() => null);
    if (!response.ok) {
        const detail = data?.detail;
        const message = Array.isArray(detail)
            ? detail.map(issue => issue.msg).join(", ")
            : detail;
        throw new Error(message || `Detection failed (HTTP ${response.status}).`);
    }

    if (!data) throw new Error("Invalid response from the server.");
    return data;
}
