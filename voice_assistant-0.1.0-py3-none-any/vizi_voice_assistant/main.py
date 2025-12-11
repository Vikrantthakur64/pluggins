import os
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from dotenv import load_dotenv
import uvicorn

from routes.transcribe import router as transcribe_router
from routes.tts_route import router as tts_router
from utils.logger import setup_logger
from config import get_settings

# Load environment variables
load_dotenv()

# Initialize logger
logger = setup_logger(
    name="vizi_voice_assistant",
    log_level=logging.INFO,
    log_file=os.getenv("LOG_FILE")
)

# Load settings
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan manager for startup and shutdown events.
    
    Handles resource initialization and cleanup.
    """
    # Startup
    logger.info("=" * 50)
    logger.info("Starting Vizi Voice Assistant API")
    logger.info(f"LLM Provider: {settings.LLM_PROVIDER}")
    logger.info(f"Deepgram TTS Model: {settings.DEEPGRAM_TTS_MODEL}")
    logger.info(f"Deepgram STT Model: {settings.DEEPGRAM_STT_MODEL}")
    logger.info(f"Environment: {os.getenv('ENVIRONMENT', 'development')}")
    logger.info("=" * 50)
    
    yield
    
    # Shutdown
    logger.info("Shutting down Vizi Voice Assistant API")
    logger.info("Cleanup completed")


# Initialize FastAPI app
app = FastAPI(
    title="Vizi Voice Assistant API",
    description="AI-powered voice assistant with speech-to-text, LLM response generation, and text-to-speech",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)


# Middleware Configuration
# -----------------------

# CORS Middleware
allowed_origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=3600,
)

# GZip Compression Middleware
app.add_middleware(GZipMiddleware, minimum_size=1000)


# Exception Handlers
# ------------------

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, 
    exc: RequestValidationError
) -> JSONResponse:
    """Handle request validation errors with detailed messages."""
    logger.warning(f"Validation error on {request.url.path}: {exc.errors()}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "detail": exc.errors(),
            "body": exc.body,
            "message": "Request validation failed"
        }
    )


@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request, 
    exc: Exception
) -> JSONResponse:
    """Handle unexpected errors gracefully."""
    logger.error(
        f"Unhandled exception on {request.url.path}: {exc}",
        exc_info=True
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "message": "An unexpected error occurred",
            "detail": str(exc) if os.getenv("DEBUG", "false").lower() == "true" else "Internal server error"
        }
    )


# Request Logging Middleware
# --------------------------

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming requests and response times."""
    import time
    
    start_time = time.perf_counter()
    
    # Log request
    logger.info(f"➡️  {request.method} {request.url.path}")
    
    # Process request
    response = await call_next(request)
    
    # Calculate duration
    duration = time.perf_counter() - start_time
    
    # Log response
    logger.info(
        f"⬅️  {request.method} {request.url.path} "
        f"- Status: {response.status_code} "
        f"- Duration: {duration:.3f}s"
    )
    
    return response


# Health Check Endpoint
# ---------------------

@app.get("/health", tags=["Health"])
async def health_check():
    """
    Health check endpoint to verify API is running.
    
    Returns:
        Service status and configuration info
    """
    return {
        "status": "healthy",
        "service": "Vizi Voice Assistant API",
        "version": "1.0.0",
        "llm_provider": settings.LLM_PROVIDER,
        "deepgram_tts_model": settings.DEEPGRAM_TTS_MODEL
    }


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Welcome to Vizi Voice Assistant API",
        "docs": "/docs",
        "health": "/health"
    }


# Include Routers
# ---------------

app.include_router(
    transcribe_router,
    prefix="/api/v1",
    tags=["Transcription"]
)

app.include_router(
    tts_router,
    prefix="/api/v1",
    tags=["Text-to-Speech"]
)


# Main Entry Point
# ----------------

if __name__ == "__main__":
    # Configuration
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    reload = os.getenv("ENVIRONMENT", "development") == "development"
    workers = int(os.getenv("WORKERS", 1))
    
    logger.info(f"Starting server on {host}:{port}")
    
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers if not reload else 1,  # Workers don't work with reload
        log_level="info",
        access_log=True
    )
