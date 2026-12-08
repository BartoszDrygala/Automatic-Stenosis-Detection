import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.services import image_service


def test_detection_response_matches_api_schema(monkeypatch):
    contour = np.array([[[0, 0]], [[1, 1]], [[1, 0]]], dtype=np.int32)
    monkeypatch.setattr(
        routes,
        "process_mask",
        lambda mask: [{"severity": 0.5, "contour": contour}],
    )
    monkeypatch.setattr(
        routes,
        "create_visualization",
        lambda mask, detections: "data:image/png;base64,",
    )

    success, encoded_image = cv2.imencode(".png", np.zeros((2, 3), dtype=np.uint8))
    assert success

    response = TestClient(app).post(
        "/api/v1/detections",
        files={"file": ("1.png", encoded_image.tobytes(), "image/png")},
    )

    assert response.status_code == 200
    assert response.json() == {
        "filename": "1.png",
        "image_width": 3,
        "image_height": 2,
        "detection_count": 1,
        "detections": [
            {
                "id": 0,
                "severity": 0.5,
                "contour": [[0, 0], [1, 1], [1, 0]],
            }
        ],
        "visualization": "data:image/png;base64,",
    }


def test_detection_rejects_large_dimensions_before_decoding(monkeypatch):
    success, encoded_image = cv2.imencode(".png", np.zeros((2, 3), dtype=np.uint8))
    assert success
    monkeypatch.setattr(image_service, "MAX_IMAGE_PIXELS", 5)

    def unexpected_decode(*args, **kwargs):
        raise AssertionError("Oversized PNG reached the pixel decoder")

    monkeypatch.setattr(image_service.cv2, "imdecode", unexpected_decode)

    response = TestClient(app).post(
        "/api/v1/detections",
        files={"file": ("large.png", encoded_image.tobytes(), "image/png")},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "Image dimensions are too large."}
