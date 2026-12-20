from contextlib import asynccontextmanager

import torch
from anyio import CapacityLimiter
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from mysql.connector import Error as MySQLError

from app.api.accounts import router as account_router
from app.api.limits import RequestSizeLimit
from app.api.routes import router
from app.core.config import Settings
from app.ml.registry import ModelRegistry
from app.services.inference import InferenceService
from app.services.store import Store


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        torch.set_num_threads(config.cpu_threads)
        models = ModelRegistry.load(config.weights_dir)
        app.state.store = Store(config.db_config) if config.db_config else None
        app.state.settings = config
        app.state.limiter = CapacityLimiter(config.max_concurrent)
        app.state.inference = InferenceService(models, config.max_pixels)
        try:
            yield
        finally:
            del app.state.inference

    app = FastAPI(
        title="MobilePlantViT API",
        description="Route leaf photos to a crop-specific disease and pest classifier.",
        version="1.0.0",
        lifespan=lifespan,
    )
    # Reserve 64 KiB for multipart boundaries and metadata beyond the file limit.
    app.add_middleware(RequestSizeLimit, max_bytes=config.max_upload_bytes + 65536)
    app.include_router(router)
    app.include_router(account_router)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        # Avoid echoing passwords or other submitted data in validation errors.
        details = [{k: e[k] for k in ("loc", "msg", "type")} for e in error.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.exception_handler(MySQLError)
    async def unavailable(request, error):
        return JSONResponse(
            status_code=503, content={"detail": "MySQL is unavailable. Please try again."}
        )

    return app


app = create_app()
