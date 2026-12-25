"""Forms that a signed-in user chose to save: the template and the checked answers, never the source files."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from psycopg.types.json import Jsonb

import db
from docfill.api import MEDIA_TYPES, read, sample, sample_file
from docfill.documents import DocumentError
from docfill.template import parse_template
from tenancy import tenant_id

router = APIRouter(prefix="/fills")
MAX_RESULT_BYTES = 5 * 1024 * 1024
MAX_SAVED = 50


def parse_result(text: str) -> Jsonb:
    if len(text.encode()) > MAX_RESULT_BYTES:
        raise HTTPException(413, "This form is too large to save.")
    try:
        result = json.loads(text)
    except ValueError as exc:
        raise HTTPException(400, "Invalid form") from exc
    if not isinstance(result, dict):
        raise HTTPException(400, "Invalid form")
    return Jsonb(result)


@router.get("")
def list_saved() -> list[dict]:
    with db.get_connection() as conn:
        return conn.execute("SELECT id, name, updated_at FROM saved_fills WHERE tenant_id = %s ORDER BY updated_at DESC",
                            (tenant_id(),)).fetchall()


@router.post("", status_code=201)
def create(result: str = Form(...), template: UploadFile | None = File(None), sample_id: str = Form("")) -> dict:
    if sample_id:
        item = sample(sample_id)
        name, data = sample_file(item, item["template"])
    elif template is not None:
        name, data = read(template)
    else:
        raise HTTPException(400, "The template is missing.")
    try:
        parse_template(name, data)
    except DocumentError as exc:
        raise HTTPException(400, str(exc)) from exc
    content = parse_result(result)
    with db.get_connection() as conn:
        # One save at a time per user, so that two tabs cannot pass the limit together.
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (tenant_id(),))
        count = conn.execute("SELECT count(*) AS n FROM saved_fills WHERE tenant_id = %s", (tenant_id(),)).fetchone()["n"]
        if count >= MAX_SAVED:
            raise HTTPException(409, f"You can save up to {MAX_SAVED} forms. Delete one first.")
        return conn.execute("INSERT INTO saved_fills (name, template, result) VALUES (%s, %s, %s) RETURNING id",
                            (name, data, content)).fetchone()


@router.put("/{fill_id}", status_code=204)
def update(fill_id: UUID, result: str = Form(...)) -> Response:
    content = parse_result(result)
    with db.get_connection() as conn:
        done = conn.execute("UPDATE saved_fills SET result = %s, updated_at = now() WHERE tenant_id = %s AND id = %s",
                            (content, tenant_id(), fill_id)).rowcount
    if not done:
        raise HTTPException(404, "This saved form no longer exists.")
    return Response(status_code=204)


@router.get("/{fill_id}")
def load(fill_id: UUID) -> dict:
    with db.get_connection() as conn:
        row = conn.execute("SELECT id, name, result FROM saved_fills WHERE tenant_id = %s AND id = %s",
                           (tenant_id(), fill_id)).fetchone()
    if not row:
        raise HTTPException(404, "This saved form no longer exists.")
    return row


@router.get("/{fill_id}/template")
def load_template(fill_id: UUID) -> Response:
    with db.get_connection() as conn:
        row = conn.execute("SELECT name, template FROM saved_fills WHERE tenant_id = %s AND id = %s",
                           (tenant_id(), fill_id)).fetchone()
    if not row:
        raise HTTPException(404, "This saved form no longer exists.")
    return Response(bytes(row["template"]), media_type=MEDIA_TYPES[Path(row["name"]).suffix.lower()],
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(row['name'])}"})


@router.delete("/{fill_id}", status_code=204)
def delete(fill_id: UUID) -> Response:
    with db.get_connection() as conn:
        done = conn.execute("DELETE FROM saved_fills WHERE tenant_id = %s AND id = %s", (tenant_id(), fill_id)).rowcount
    if not done:
        raise HTTPException(404, "This saved form no longer exists.")
    return Response(status_code=204)
