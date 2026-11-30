from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from synthetic_pad import api
from synthetic_pad.domain import RgbImage


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(api, "DATABASE_PATH", tmp_path / "attacks.sqlite3")
    return TestClient(api.app)


def png(image: RgbImage) -> bytes:
    _, buffer = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return buffer.tobytes()


def upload_status(client: TestClient, content: bytes) -> int:
    return client.post("/attacks", files={"image": ("face.png", content, api.PNG)}).status_code


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_an_uploaded_image_comes_back_as_a_stored_attack(
    client: TestClient, face_like_image: RgbImage
) -> None:
    created = client.post("/attacks", files={"image": ("face.png", png(face_like_image))})
    assert created.status_code == 201
    attack = created.json()
    assert (attack["height"], attack["width"]) == face_like_image.shape[:2]
    assert attack["generator"]["generator"] == "moire"

    assert client.get(f"/attacks/{attack['id']}").json() == attack
    stored = client.get(f"/attacks/{attack['id']}/image")
    assert stored.headers["content-type"] == api.PNG
    decoded = cv2.imdecode(np.frombuffer(stored.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == face_like_image.shape
    assert not np.array_equal(decoded[..., ::-1], face_like_image)


@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_an_upload_that_is_not_an_image_is_rejected(client: TestClient, content: bytes) -> None:
    assert upload_status(client, content) == 400


def test_an_upload_over_the_limit_is_rejected(
    client: TestClient, face_like_image: RgbImage, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 16)
    assert upload_status(client, png(face_like_image)) == 413


@pytest.mark.parametrize("path", ["/attacks/1", "/attacks/1/image"])
def test_an_unknown_attack_is_not_found(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 404


@pytest.mark.parametrize("path", ["/health", "/openapi.json", "/attacks/1"])
def test_every_response_carries_the_security_headers(client: TestClient, path: str) -> None:
    headers = client.get(path).headers
    assert all(headers[name] == value for name, value in api.SECURITY_HEADERS.items())


def test_the_openapi_description_declares_the_image_route_as_png(client: TestClient) -> None:
    route = client.get("/openapi.json").json()["paths"]["/attacks/{attack_id}/image"]
    assert list(route["get"]["responses"]["200"]["content"]) == [api.PNG]
