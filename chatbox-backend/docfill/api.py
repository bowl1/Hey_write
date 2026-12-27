"""HTTP endpoints. Files are processed in memory and never stored."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse

from . import tracing
from .agent import Run
from .documents import MAX_FILE_BYTES, DocumentError, parse_document, preview
from .llm import DeepSeek, ModelError, embed_texts
from .template import export_template, parse_template

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/fill")
MAX_FILES = 10
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
SAMPLES = json.loads((SAMPLES_DIR / "samples.json").read_text(encoding="utf-8"))
MEDIA_TYPES = {
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pdf": "application/pdf",
}
_slots = threading.BoundedSemaphore(2)  # simultaneous runs per server


RUNS_PER_VISITOR = 10  # an hour
RUNS_PER_DAY = 100  # per server, whoever asks: each run calls paid models
_runs: list[tuple[float, str]] = []
_runs_lock = threading.Lock()


def count_run(request: Request) -> None:
    """The page is public, so limit what one visitor, and all of them together, can spend."""
    visitor = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (request.client.host if request.client else "")
    now = time.time()
    with _runs_lock:
        _runs[:] = [run for run in _runs if run[0] > now - 86400]
        if len(_runs) >= RUNS_PER_DAY:
            raise HTTPException(429, "HeyWrite has reached its limit for today. Please try again tomorrow.")
        if sum(who == visitor and when > now - 3600 for when, who in _runs) >= RUNS_PER_VISITOR:
            raise HTTPException(429, "You have filled in many forms this hour. Please try again later.")
        _runs.append((now, visitor))


def read(upload: UploadFile) -> tuple[str, bytes]:
    return (upload.filename or "file")[-120:], upload.file.read(MAX_FILE_BYTES + 1)


def sample(sample_id: str) -> dict:
    found = next((item for item in SAMPLES if item["id"] == sample_id), None)
    if not found:
        raise HTTPException(404, "Example not found")
    return found


def sample_file(item: dict, name: str) -> tuple[str, bytes]:
    return name, (SAMPLES_DIR / item["id"] / name).read_bytes()


def known_file(sample_id: str, name: str) -> dict:
    item = sample(sample_id)
    if name not in [item["template"], *item["files"]]:
        raise HTTPException(404, "File not found")
    return item


@router.get("/samples")
def samples() -> list[dict]:
    return SAMPLES


@router.get("/samples/{sample_id}/{name}")
def download_sample(sample_id: str, name: str, inline: bool = False) -> FileResponse:
    item = known_file(sample_id, name)
    return FileResponse(SAMPLES_DIR / item["id"] / name, filename=name,
                        content_disposition_type="inline" if inline else "attachment")


@router.get("/samples/{sample_id}/{name}/preview")
def preview_sample(sample_id: str, name: str) -> list[dict]:
    return preview(*sample_file(known_file(sample_id, name), name))


@router.post("/run")
def run(request: Request, template: UploadFile | None = File(None), files: list[UploadFile] = File(default=[]),
        sample_id: str = Form("")) -> StreamingResponse:
    if sample_id:
        item = sample(sample_id)
        template_file = sample_file(item, item["template"])
        source_files = [sample_file(item, name) for name in item["files"]]
    else:
        if template is None or not files:
            raise HTTPException(400, "Add a template and at least one file.")
        if len(files) > MAX_FILES:
            raise HTTPException(400, f"Add at most {MAX_FILES} files.")
        template_file, source_files = read(template), [read(f) for f in files]
    try:
        parsed = parse_template(*template_file)
        llm = DeepSeek()
    except DocumentError as exc:
        raise HTTPException(400, str(exc)) from exc
    except ModelError as exc:
        raise HTTPException(503, str(exc)) from exc
    count_run(request)

    def events():
        # Taken here, not above: this always reaches `finally`, even if the client leaves early.
        if not _slots.acquire(blocking=False):
            yield json.dumps({"type": "error", "message": "The service is busy. Please try again in a minute."}) + "\n"
            return
        trace = tracing.start("fill a form", source=sample_id or "own files", files=len(source_files), blanks=len(parsed.slots))
        try:
            documents = []
            for number, file in enumerate(source_files, 1):  # reported one by one: photos are slow, and proxies hang up
                yield json.dumps({"type": "step", "group": "", "icon": "file", "text": f"Reading {file[0]}"}) + "\n"
                with tracing.step(f"read file {number}", parent=trace):
                    documents.append(parse_document(f"D{number}", *file))
            for event in Run(llm, parsed, documents, embed_texts, trace).stream():
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except (DocumentError, ModelError) as exc:
            trace.failed(exc)
            yield json.dumps({"type": "error", "message": str(exc)}) + "\n"
        except Exception as exc:
            trace.failed(exc)
            logger.error("Fill run failed", exc_info=True)
            yield json.dumps({"type": "error", "message": "Something went wrong. Please try again."}) + "\n"
        finally:
            trace.end()
            _slots.release()

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.post("/export")
def export(template: UploadFile | None = File(None), sample_id: str = Form(""), answers: str = Form(...)) -> Response:
    try:
        values = json.loads(answers)
    except ValueError as exc:
        raise HTTPException(400, "Invalid answers") from exc
    if not isinstance(values, dict) or not all(isinstance(v, str) for v in values.values()):
        raise HTTPException(400, "Invalid answers")
    if sample_id:
        item = sample(sample_id)
        name, data = sample_file(item, item["template"])
    elif template is not None:
        name, data = read(template)
    else:
        raise HTTPException(400, "The template is missing.")
    try:
        output = export_template(name, data, values)
    except DocumentError as exc:
        raise HTTPException(400, str(exc)) from exc
    path = Path(name)
    return Response(output, media_type=MEDIA_TYPES[path.suffix.lower()], headers={
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(path.stem + '-filled' + path.suffix)}"})
