import logging

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from docfill.api import router as fill_router
from saved import router as saved_router
from tenancy import authenticate, ensure_workspace, tenant_context

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
load_dotenv()
app = FastAPI()


@app.middleware("http")
async def account_middleware(request, call_next):
    """Filling a form needs no account and touches no database. Everything else belongs to a signed-in user."""
    path = request.url.path
    if request.method == "OPTIONS" or path == "/health" or path.startswith("/fill/"):
        return await call_next(request)
    try:
        user = await authenticate(request.headers.get("authorization"))
    except HTTPException as exc:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)
    with tenant_context(str(user.id)):
        try:
            await run_in_threadpool(ensure_workspace)
            return await call_next(request)
        except Exception:
            logger.error("Saved forms are unavailable", exc_info=True)
            return JSONResponse({"detail": "Saved forms are unavailable right now. Please try again."}, status_code=503)


# Added last, so that it also covers the errors above.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(fill_router)
app.include_router(saved_router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
