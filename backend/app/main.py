
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router


FRONTEND_FILE = (
    Path(__file__).resolve().parent.parent.parent
    / "frontend"
    / "index.html"
)

app = FastAPI(
    title="Stenosis Detection API",
    description="API for automatic detection of stenosis in coronary angiography images.",
    version="1.0.0"
)

app.include_router(router)

for folder in ("css", "js"):
    directory = FRONTEND_FILE.parent / folder
    if directory.is_dir():
        app.mount(f"/{folder}", StaticFiles(directory=directory), name=folder)


@app.get("/health")
async def health_check():
    return {"status": "working!"}


@app.get("/", include_in_schema=False)
async def frontend():
    return FileResponse(FRONTEND_FILE, media_type="text/html")
