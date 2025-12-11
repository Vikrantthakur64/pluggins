# vizi_voice_assistant/routes/__init__.py
"""
Routes module for Vizi Voice Assistant API.

Exposes transcription and text-to-speech endpoints.
"""

from .transcribe import router as transcribe_router
from .tts_route import router as tts_router

__all__ = ["transcribe_router", "tts_router"]
