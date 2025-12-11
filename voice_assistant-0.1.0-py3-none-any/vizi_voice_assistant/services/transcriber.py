import asyncio
import logging
from typing import Optional
from deepgram import DeepgramClient, PrerecordedOptions, FileSource
from deepgram.clients.prerecorded import PrerecordedResponse

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
DEFAULT_MODEL = "nova-3"
DEFAULT_TIMEOUT = 60
DEFAULT_RETRIES = 3
RETRY_DELAY = 2.0
MAX_AUDIO_SIZE = 10 * 1024 * 1024  # 10MB


class DeepgramTranscriber:
    """Deepgram audio transcription service with retry logic."""
    
    def __init__(
        self, 
        api_key: str, 
        timeout: int = DEFAULT_TIMEOUT, 
        retries: int = DEFAULT_RETRIES
    ) -> None:
        """
        Initialize Deepgram transcriber.
        
        Args:
            api_key: Deepgram API key
            timeout: Request timeout in seconds
            retries: Number of retry attempts on failure
            
        Raises:
            ValueError: If API key is empty
        """
        if not api_key or not api_key.strip():
            raise ValueError("Deepgram API key cannot be empty")
        
        self.api_key = api_key.strip()
        self.timeout = timeout
        self.retries = max(1, retries)  # Ensure at least 1 attempt
        self.deepgram = DeepgramClient(api_key)
        
        logger.info(
            f"DeepgramTranscriber initialized with model={DEFAULT_MODEL}, "
            f"timeout={timeout}s, retries={retries}"
        )

    async def transcribe(self, audio_data: bytes) -> Optional[str]:
        """
        Transcribe audio data to text with retry logic.
        
        Args:
            audio_data: Raw audio bytes to transcribe
            
        Returns:
            Transcribed text or None if transcription fails
        """
        if not audio_data:
            logger.warning("Empty audio data provided")
            return None
        
        if len(audio_data) > MAX_AUDIO_SIZE:
            logger.error(f"Audio size {len(audio_data)} exceeds limit {MAX_AUDIO_SIZE}")
            return None
        
        for attempt in range(self.retries):
            try:
                logger.info(
                    f"Transcription attempt {attempt + 1}/{self.retries} "
                    f"(audio size: {len(audio_data)} bytes)"
                )
                
                payload: FileSource = {"buffer": audio_data}
                options = PrerecordedOptions(
                    model=DEFAULT_MODEL,
                    smart_format=True,
                    punctuate=True,
                    utterances=False
                )
                
                response: PrerecordedResponse = (
                    self.deepgram.listen.rest.v("1").transcribe_file(payload, options)
                )
                
                transcript = self._extract_transcript(response)
                
                if transcript:
                    logger.info(
                        f"Transcription successful (length: {len(transcript)} chars)"
                    )
                    return transcript
                else:
                    logger.warning("Empty transcript received from Deepgram")
                    
            except Exception as e:
                logger.error(
                    f"Transcription attempt {attempt + 1}/{self.retries} failed: {e}",
                    exc_info=True
                )
                
                if attempt < self.retries - 1:
                    logger.info(f"Retrying in {RETRY_DELAY} seconds...")
                    await asyncio.sleep(RETRY_DELAY)
                else:
                    logger.error("All transcription attempts exhausted")
        
        return None

    @staticmethod
    def _extract_transcript(response: PrerecordedResponse) -> Optional[str]:
        """
        Extract transcript text from Deepgram response.
        
        Args:
            response: Deepgram API response object
            
        Returns:
            Extracted transcript or None if not available
        """
        try:
            if not response.results:
                return None
            
            channels = response.results.channels
            if not channels or len(channels) == 0:
                return None
            
            alternatives = channels[0].alternatives
            if not alternatives or len(alternatives) == 0:
                return None
            
            transcript = alternatives[0].transcript
            return transcript.strip() if transcript else None
            
        except (AttributeError, IndexError) as e:
            logger.error(f"Error extracting transcript: {e}")
            return None
