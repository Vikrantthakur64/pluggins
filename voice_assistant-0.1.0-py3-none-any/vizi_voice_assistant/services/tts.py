import logging
from typing import Optional
from deepgram import DeepgramClient, SpeakOptions
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
DEFAULT_TTS_MODEL = "aura-2-thalia-en"
MAX_TEXT_LENGTH = 2000
MIN_TEXT_LENGTH = 1


class ConvertToSpeech:
    """Deepgram text-to-speech conversion service."""
    
    @staticmethod
    async def text_to_speech(text: str, api_key: str) -> Optional[bytes]:
        """
        Convert text to speech audio using Deepgram TTS API.
        
        Args:
            text: Text to convert to speech
            api_key: Deepgram API key
            
        Returns:
            Audio bytes in MP3 format or None if conversion fails
        """
        # Validate inputs
        if not api_key or not api_key.strip():
            logger.error("Empty Deepgram API key provided")
            return None
        
        if not text or not text.strip():
            logger.warning("Empty text provided for TTS")
            return None
        
        text = text.strip()
        
        if len(text) < MIN_TEXT_LENGTH:
            logger.warning(f"Text too short: {len(text)} chars")
            return None
        
        if len(text) > MAX_TEXT_LENGTH:
            logger.warning(
                f"Text length {len(text)} exceeds maximum {MAX_TEXT_LENGTH}, truncating"
            )
            text = text[:MAX_TEXT_LENGTH]
        
        try:
            # Get model configuration
            model = os.getenv("DEEPGRAM_TTS_MODEL", DEFAULT_TTS_MODEL).strip()
            logger.info(
                f"Converting text to speech (model={model}, length={len(text)} chars)"
            )
            
            # Initialize client and options
            deepgram = DeepgramClient(api_key.strip())
            options = SpeakOptions(
                model=model,
                encoding="mp3",
                sample_rate=24000
            )
            
            # Generate speech
            response = deepgram.speak.v("1").stream_memory(
                {"text": text}, 
                options
            )
            
            if not response or not response.stream:
                logger.error("Empty response from Deepgram TTS")
                return None
            
            audio_bytes = response.stream.getvalue()
            
            if not audio_bytes:
                logger.error("No audio data in TTS response")
                return None
            
            logger.info(f"TTS successful (audio size: {len(audio_bytes)} bytes)")
            return audio_bytes
            
        except AttributeError as e:
            logger.error(f"TTS API response error: {e}", exc_info=True)
            return None
        except ValueError as e:
            logger.error(f"TTS configuration error: {e}", exc_info=True)
            return None
        except Exception as e:
            logger.error(f"TTS generation error: {e}", exc_info=True)
            return None
    
    @staticmethod
    def get_available_models() -> list[str]:
        """
        Get list of available Deepgram TTS models.
        
        Returns:
            List of model identifiers
        """
        return [
            "aura-2-thalia-en",
            "aura-2-stella-en",
            "aura-2-athena-en",
            "aura-2-hera-en",
            "aura-2-orion-en",
            "aura-2-arcas-en",
            "aura-2-perseus-en",
            "aura-2-angus-en",
            "aura-2-orpheus-en",
            "aura-2-helios-en",
            "aura-2-zeus-en"
        ]
