"""An HTTP service that turns an uploaded image into a display recapture attack and keeps
every attack it produced in SQLite."""

import json
import os
import sqlite3
from collections.abc import Awaitable, Callable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile, status

from synthetic_pad.domain import RgbImage, content_digest
from synthetic_pad.generators.moire import MoireRecaptureGenerator

DATABASE_PATH = Path(os.environ.get("SYNTHETIC_PAD_DATABASE", "attacks.sqlite3"))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
PNG = "image/png"
SCHEMA = """
CREATE TABLE IF NOT EXISTS attacks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    input_digest TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    generator TEXT NOT NULL,
    image BLOB NOT NULL
)
"""
INSERT_ATTACK = (
    "INSERT INTO attacks (created_at, input_digest, width, height, generator, image)"
    " VALUES (?, ?, ?, ?, ?, ?)"
)
SELECT_RECORD = (
    "SELECT id, created_at, input_digest, width, height, generator FROM attacks WHERE id = ?"
)
SELECT_IMAGE = "SELECT image FROM attacks WHERE id = ?"
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Cross-Origin-Resource-Policy": "same-origin",
}

app = FastAPI(title="synthetic-pad")
generator = MoireRecaptureGenerator()


@app.middleware("http")
async def add_security_headers(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    response = await call_next(request)
    response.headers.update(SECURITY_HEADERS)
    return response


def open_database() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute(SCHEMA)
    return connection


def decode(upload: bytes) -> RgbImage:
    pixels = cv2.imdecode(np.frombuffer(upload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "the upload is not a decodable image")
    return np.asarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def encode_png(image: RgbImage) -> bytes:
    _, buffer = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return buffer.tobytes()


def record(row: sqlite3.Row) -> dict[str, object]:
    return {**dict(row), "generator": json.loads(row["generator"])}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/attacks", status_code=status.HTTP_201_CREATED)
def create_attack(image: Annotated[UploadFile, File()]) -> dict[str, object]:
    upload = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(upload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "the upload exceeds 10 MiB")
    if not upload:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "the upload is empty")
    bona_fide = decode(upload)
    attack = generator.generate(bona_fide)
    height, width = attack.shape[:2]
    with closing(open_database()) as database, database:
        cursor = database.execute(
            INSERT_ATTACK,
            (
                datetime.now(UTC).isoformat(),
                f"{content_digest(bona_fide):016x}",
                width,
                height,
                json.dumps(generator.describe()),
                encode_png(attack),
            ),
        )
        row = database.execute(SELECT_RECORD, (cursor.lastrowid,)).fetchone()
    return record(row)


def find_attack(query: str, attack_id: int) -> sqlite3.Row:
    with closing(open_database()) as database:
        row: sqlite3.Row | None = database.execute(query, (attack_id,)).fetchone()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no attack with id {attack_id}")
    return row


@app.get("/attacks/{attack_id}")
def read_attack(attack_id: int) -> dict[str, object]:
    return record(find_attack(SELECT_RECORD, attack_id))


@app.get(
    "/attacks/{attack_id}/image",
    response_class=Response,
    responses={status.HTTP_200_OK: {"content": {PNG: {}}}},
)
def read_attack_image(attack_id: int) -> Response:
    return Response(find_attack(SELECT_IMAGE, attack_id)["image"], media_type=PNG)
