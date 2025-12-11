import base64
import os
import time
from typing import Dict, Any
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from ..services.transcriber import DeepgramTranscriber
from ..services.tts import ConvertToSpeech
from ..services.responder import Responsellm

router = APIRouter()

# Constants
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

@router.post("/transcribe", response_model=Dict[str, Any])
async def transcribe_audio(audio: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Transcribe audio file, generate AI response, and convert to speech.
    
    Args:
        audio: Audio file upload (max 10MB)
        
    Returns:
        Dictionary with transcript, response, and base64-encoded audio
    """
    start_time = time.perf_counter()  # More precise than time.time()
    
    try:
        # Validate API key
        deepgram_api_key = os.getenv("DEEPGRAM_API_KEY")
        if not deepgram_api_key:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="DEEPGRAM_API_KEY not configured"
            )

        # Read and validate audio data
        audio_data = await audio.read()
        if len(audio_data) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Audio file exceeds {MAX_FILE_SIZE // (1024 * 1024)}MB limit"
            )

        # Process audio through pipeline
        transcriber = DeepgramTranscriber(deepgram_api_key)
        transcript = await transcriber.transcribe(audio_data)
        
        if not transcript:
            return {
                "transcript": None,
                "response": None,
                "latency": time.perf_counter() - start_time
            }
        
        response = await Responsellm.generate_response(transcript)
        
        if not response:
            return {
                "transcript": transcript,
                "response": None,
                "latency": time.perf_counter() - start_time
            }
        
        audio_response = await ConvertToSpeech.text_to_speech(response, deepgram_api_key)
        total_latency = time.perf_counter() - start_time

        # Build response
        result = {
            "transcript": transcript,
            "response": response,
            "latency": round(total_latency, 3)
        }
        
        if audio_response:
            result["audio"] = base64.b64encode(audio_response).decode("utf-8")
            result["audio_format"] = "mp3"

        return result
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Processing error: {str(e)}"
        )
