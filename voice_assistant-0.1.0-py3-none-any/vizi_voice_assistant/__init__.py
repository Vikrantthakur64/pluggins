# vizi_voice_assistant/__init__.py
"""
Vizi Voice Assistant - AI-Powered Voice Interaction Platform

A comprehensive voice assistant API providing speech-to-text transcription,
LLM-powered response generation, and text-to-speech conversion using
Deepgram and modern LLM providers (OpenAI, Groq).

Main Components:
    - Speech Recognition: Deepgram Nova-3 model
    - Response Generation: OpenAI GPT-4o or Groq Llama models
    - Text-to-Speech: Deepgram Aura-2 voices
    
Example:
    >>> from vizi_voice_assistant import get_settings, DeepgramTranscriber
    >>> settings = get_settings()
    >>> transcriber = DeepgramTranscriber(settings.DEEPGRAM_API_KEY)
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__license__ = "MIT"

# Configuration
from .config import Settings, get_settings

# Service layer
from .services.responder import Responsellm
from .services.transcriber import DeepgramTranscriber
from .services.tts import ConvertToSpeech

# Route layer (models and routers)
from .routes.transcribe import router as transcribe_router
from .routes.tts_route import router as tts_router, TTSRequest

# Utils
from .utils.logger import setup_logger, get_logger

__all__ = [
    # Version info
    "__version__",
    "__author__",
    "__license__",
    
    # Configuration
    "Settings",
    "get_settings",
    
    # Services
    "Responsellm",
    "DeepgramTranscriber",
    "ConvertToSpeech",
    
    # Routers
    "transcribe_router",
    "tts_router",
    
    # Models
    "TTSRequest",
    
    # Utils
    "setup_logger",
    "get_logger",
]


def get_version() -> str:
    """
    Get the current version of Vizi Voice Assistant.
    
    Returns:
        Version string
    """
    return __version__


# Package-level initialization logging
import logging
_logger = logging.getLogger(__name__)
_logger.info(f"Vizi Voice Assistant v{__version__} initialized")
