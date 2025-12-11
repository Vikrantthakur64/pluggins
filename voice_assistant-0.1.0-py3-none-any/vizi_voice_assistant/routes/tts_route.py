import base64
import os
import time
from typing import Dict, Any
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from ..services.tts import ConvertToSpeech

router = APIRouter()

# Constants
MAX_TEXT_LENGTH = 2000


class TTSRequest(BaseModel):
    """Request model for text-to-speech conversion."""
    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_LENGTH,
        description="Text to convert to speech"
    )
    
    @field_validator('text')
    @classmethod
    def validate_text_not_empty(cls, v: str) -> str:
        """Validate that text is not just whitespace."""
        if not v.strip():
            raise ValueError("Text input cannot be empty or whitespace only")
        return v.strip()


@router.post("/text-to-speech", response_model=Dict[str, Any])
async def text_to_speech_api(request: TTSRequest) -> Dict[str, Any]:
    """
    Convert text to speech using Deepgram TTS API.
    
    Args:
        request: TTSRequest containing text to convert
        
    Returns:
        Dictionary with base64-encoded audio and format
        
    Raises:
        HTTPException: If API key missing, text invalid, or conversion fails
    """
    start_time = time.perf_counter()

    try:
        # Validate API key
        deepgram_api_key = os.getenv("DEEPGRAM_API_KEY")
        if not deepgram_api_key:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="DEEPGRAM_API_KEY not configured"
            )

        # Generate speech
        audio_response = await ConvertToSpeech.text_to_speech(
            request.text, 
            deepgram_api_key
        )

        if not audio_response:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to generate speech: Empty response from TTS service"
            )

        # Encode and return
        latency = time.perf_counter() - start_time
        audio_base64 = base64.b64encode(audio_response).decode("utf-8")
        
        return {
            "audio": audio_base64,
            "audio_format": "mp3",
            "text_length": len(request.text),
            "latency": round(latency, 3)
        }

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"TTS processing error: {str(e)}"
        )
