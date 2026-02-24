"""
Aquila AI - FastAPI Main Application

Idhu dhaan backend-oda main entry point. FastAPI server, middleware,
routes ellam inga irundhu dhaan wire aagudhu.
"""

import sys
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from .api.routes import router
from .core.config import settings

# Loguru setup: clean stdout logs with timestamps
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level=settings.LOG_LEVEL
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles startup & shutdown hooks cleanly."""
    # Startup - models-a lazy-aa load pannuvom, illana server boot romba slow aagum
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info(f"Environment: {settings.ENVIRONMENT}")
    logger.info(f"Debug mode: {settings.DEBUG}")
    
    logger.info("Initializing services...")
    
    yield
    
    # Shutdown - tata bye bye
    logger.info("Shutting down...")


app = FastAPI(
    title=settings.APP_NAME,
    description="""
    ## 🦅 Aquila AI - Stock Market Intelligence Platform
    
    An AI-powered platform for stock price predictions using 
    ensemble deep learning models (Transformer + LSTM).
    
    ### Features
    - **Predictions**: Multi-step price forecasts with confidence scores
    - **Risk Analysis**: VaR, Sharpe ratio, max drawdown, volatility
    - **Explainability**: SHAP-based feature importance
    - **Real-time**: WebSocket streaming for live predictions
    
    ### Models
    - **Transformer**: Long-term pattern recognition via attention
    - **LSTM**: Short-term momentum capture
    - **Ensemble**: Intelligent fusion with market regime detection
    """,
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan
)


# CORS open pannidalam so Next.js frontend tension illama pesalam
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Payload perusa irundha GZip compress panni anuppidalam
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Tracks how long each request took (debugging-kku romba useful)."""
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = f"{process_time:.4f}"
    return response


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Quick request/response logger for keeping an eye on traffic."""
    logger.info(f"{request.method} {request.url.path}")
    response = await call_next(request)
    logger.info(f"{request.method} {request.url.path} - {response.status_code}")
    return response


app.include_router(router, prefix=settings.API_PREFIX)


@app.get("/", tags=["Root"])
async def root():
    """Simple root ping — API uyiroda irukka nu paaka."""
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "operational",
        "docs": "/docs",
        "health": f"{settings.API_PREFIX}/health"
    }


# Catch-all safety net so ugly stack traces client-kku pogadhu
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle uncaught exceptions gracefully."""
    logger.error(f"Unhandled exception: {exc!s}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc) if settings.DEBUG else "An unexpected error occurred"
        }
    )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
        workers=1 if settings.DEBUG else 4,
        log_level=settings.LOG_LEVEL.lower()
    )
