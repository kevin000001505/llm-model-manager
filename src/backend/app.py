import logging
import os
import sys
import threading

import asyncio
import json

from contextlib import asynccontextmanager
from fastapi import BackgroundTasks, FastAPI, WebSocket
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from backend.api import (
    cancel_convert,
    convert_job,
    delete_config,
    delete_revision,
    get_gpus,
    get_local_models,
    get_power,
    get_quants,
    paiton_prepare,
    paiton_pull,
    paiton_status,
    radiance_local,
    radiance_recipes,
    set_power,
    setup_local_rad,
    start_convert,
    setup_model,
    setup_paiton,
    setup_strata,
    strata_apply,
    strata_job,
    strata_presets,
    api_get_commits,
    api_get_branches,
    websocket_endpoint,
)
from backend.hf_hub import normalize_repo
from backend.ui import versioned_index
from backend.models import (
    LocalRadSetup, ModelSetup, PaitonImageReq, PaitonSetup, PowerLimitReq, RadConvertReq,
    RevisionDeleteReq, StrataApply, StrataSetup,
)
from backend.state import iter_configs, load_state, save_state
from backend.sync import sync_system
from backend.websocket import manager

log_level_str = os.environ.get("LOG_LEVEL", "INFO").upper()
log_level = getattr(logging, log_level_str, logging.INFO)

logging.basicConfig(
    level=log_level,
    format="%(asctime)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)
logger.info(f"Model Manager booted. Log level set to: {log_level_str}")


# --- Lifespan ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    state = load_state()
    from backend.cache import prune_unreferenced_revisions

    prune_unreferenced_revisions(state)
    sync_system(state, restart=False)

    # A convert job the restart cut short fails, or is followed again if rad-convert still runs.
    from backend import radconvert
    if radconvert.enabled():
        try:
            radconvert.recover()
        except Exception as e:
            logger.error(f"Recovering the radiance convert job failed: {e}")

    # sysfs power caps reset on host reboot; put the saved ones back.
    from backend.power import apply_saved
    apply_saved()

    resumed = 0
    for name, data in iter_configs(state):
        if data.get("status") == "downloading" and data.get("revision"):
            resumed += 1
            from backend.download import process_model
            req = ModelSetup(
                hf_repo=data["repo"],
                quant=data["quant"],
                mmproj=data.get("mmproj", ""),
                symlink_name=name,
                parameters=json.dumps(data["params"]),
                revision=data["revision"],
            )
            threading.Thread(target=process_model, args=(req,), daemon=True).start()
        elif data.get("status") == "downloading":
            logger.warning(f"Abandoning resume for {name}: no pinned revision in state.")
            data["status"] = "error"
            data["error_msg"] = "Interrupted download without pinned revision; redeploy."
            save_state(state)

    if resumed > 0:
        logger.info(f"Resumed {resumed} interrupted download(s).")

    async def broadcast_state():
        while True:
            await asyncio.sleep(1)
            if manager.active_connections:
                state_data = load_state()
                configs = [{"name": k, **v} for k, v in state_data.items() if k != "_meta"]
                await manager.broadcast(json.dumps({"type": "update", "data": configs}))

    broadcast_task = asyncio.create_task(broadcast_state())
    yield
    broadcast_task.cancel()


# --- App ---
# telemetry off: FastAPI's native OTel middleware is on by default and calls
# opentelemetry._logs.get_logger() with positional args that opentelemetry-api 1.46
# turned keyword-only, so every request 500s with a TypeError. This app exports no
# traces anyway (metrics come from exporter/exporter.py), so skip the middleware
# outright rather than depending on which opentelemetry-api version resolves.
app = FastAPI(
    title="Local LLM Model Manager",
    lifespan=lifespan,
    telemetry={"tracing": False, "metrics": False, "logs": False},
)
_frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
app.mount("/static", StaticFiles(directory=os.path.join(_frontend_dir, "static")), name="static")
app.mount("/js", StaticFiles(directory=os.path.join(_frontend_dir, "js")), name="js")


@app.middleware("http")
async def revalidate_ui(request, call_next):
    """The page, its JS and CSS change with every rebuild: make browsers check them (ETag, so a
    304 when unchanged) instead of guessing a cache lifetime and showing an old layout."""
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith(("/js/", "/static/")):
        response.headers["Cache-Control"] = "no-cache"
    return response


# --- UI Routes ---
@app.get("/")
async def serve_ui():
    return HTMLResponse(versioned_index(_frontend_dir), headers={"Cache-Control": "no-cache"})


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse(os.path.join(_frontend_dir, "favicon.ico"))


@app.get("/icon.jpg", include_in_schema=False)
async def icon():
    return FileResponse(os.path.join(_frontend_dir, "icon.jpg"))


# --- WebSocket ---
@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket_endpoint(websocket)


# --- API Routes ---
@app.get("/api/quants")
async def api_quants(repo: str):
    return await get_quants(normalize_repo(repo))


@app.get("/api/commits")
async def api_commits(repo: str, revision: str = "main"):
    return await api_get_commits(normalize_repo(repo), revision)


@app.get("/api/branches")
async def api_branches(repo: str):
    return await api_get_branches(normalize_repo(repo))


@app.get("/api/models")
async def api_models():
    return await get_local_models()


@app.get("/api/gpus")
async def api_gpus():
    return await get_gpus()


@app.get("/api/power")
async def api_power():
    return await get_power()


@app.post("/api/power")
async def api_power_set(req: PowerLimitReq):
    return await set_power(req)


@app.post("/api/revisions/delete")
async def api_revision_delete(req: RevisionDeleteReq):
    return await delete_revision(req)


@app.post("/api/setup")
async def api_setup(req: ModelSetup, background_tasks: BackgroundTasks):
    return await setup_model(req, background_tasks)


@app.get("/api/paiton")
async def api_paiton_status():
    return await paiton_status()


@app.post("/api/paiton")
async def api_paiton(req: PaitonSetup):
    return await setup_paiton(req)


@app.post("/api/paiton/pull")
async def api_paiton_pull(req: PaitonImageReq):
    return await paiton_pull(req)


@app.post("/api/paiton/prepare")
async def api_paiton_prepare(req: PaitonImageReq):
    return await paiton_prepare(req)


@app.post("/api/strata")
async def api_strata(req: StrataSetup):
    return await setup_strata(req)


@app.get("/api/strata/presets")
async def api_strata_presets():
    return await strata_presets()


@app.get("/api/strata/job")
async def api_strata_job():
    return await strata_job()


@app.post("/api/strata/apply")
async def api_strata_apply(req: StrataApply):
    return await strata_apply(req)


@app.get("/api/radiance/local")
async def api_radiance_local():
    return await radiance_local()


@app.post("/api/radiance/local")
async def api_radiance_local_setup(req: LocalRadSetup):
    return await setup_local_rad(req)


@app.get("/api/radiance/recipes")
async def api_radiance_recipes():
    return await radiance_recipes()


@app.post("/api/radiance/convert")
async def api_radiance_convert(req: RadConvertReq):
    return await start_convert(req)


@app.get("/api/radiance/convert")
async def api_radiance_convert_job():
    return await convert_job()


@app.post("/api/radiance/convert/cancel")
async def api_radiance_convert_cancel():
    return await cancel_convert()


@app.delete("/api/configs/{symlink_name}")
async def api_config_delete(symlink_name: str):
    return await delete_config(symlink_name)
