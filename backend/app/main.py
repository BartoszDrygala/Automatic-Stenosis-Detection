import matplotlib
matplotlib.use("Agg")

from fastapi import FastAPI

from app.api.routes import router


app = FastAPI(
    title="Stenosis Detection API",
    description="API for automatic detection of stenosis in coronary angiography images.",
    version="1.0.0"
)

app.include_router(router)

@app.get("/health")
async def health_check():
    return {"status": "working!"}
