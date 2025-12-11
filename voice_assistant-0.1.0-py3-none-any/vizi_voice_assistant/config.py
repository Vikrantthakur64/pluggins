import os
from typing import Optional, Dict, Any
from pathlib import Path
from functools import lru_cache


class Settings:
    """
    Application configuration and settings management.
    
    Centralizes all configuration including LLM prompts, API settings,
    and environment-specific parameters.
    """
    
    # Default configuration values
    DEFAULT_MAX_AUDIO_SIZE = 10 * 1024 * 1024  # 10MB
    DEFAULT_MAX_TEXT_LENGTH = 2000
    DEFAULT_TEMPERATURE = 0.9
    DEFAULT_TOP_P = 0.9
    
    def __init__(self) -> None:
        """Initialize settings from environment variables and defaults."""
        # LLM Configuration
        self.LLM_SYSTEM_PROMPT = self._get_prompt()
        self.LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").strip().lower()
        self.LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", self.DEFAULT_TEMPERATURE))
        self.LLM_TOP_P = float(os.getenv("LLM_TOP_P", self.DEFAULT_TOP_P))
        
        # API Keys
        self.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
        self.GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
        self.DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
        
        # Deepgram Configuration
        self.DEEPGRAM_TTS_MODEL = os.getenv("DEEPGRAM_TTS_MODEL", "aura-2-thalia-en").strip()
        self.DEEPGRAM_STT_MODEL = os.getenv("DEEPGRAM_STT_MODEL", "nova-3").strip()
        
        # Application Limits
        self.MAX_AUDIO_SIZE = int(os.getenv("MAX_AUDIO_SIZE", self.DEFAULT_MAX_AUDIO_SIZE))
        self.MAX_TEXT_LENGTH = int(os.getenv("MAX_TEXT_LENGTH", self.DEFAULT_MAX_TEXT_LENGTH))
        
        # Logging
        self.LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
        self.LOG_FILE = os.getenv("LOG_FILE", None)
        
        # Validate critical settings
        self._validate_settings()
    
    def _get_prompt(self) -> str:
        """
        Get the system prompt for the LLM.
        
        Loads from environment variable if set, otherwise uses default prompt.
        Supports loading from file or inline string.
        
        Returns:
            System prompt string for LLM
        """
        # Check if custom prompt is provided via environment
        custom_prompt_file = os.getenv("LLM_SYSTEM_PROMPT_FILE")
        custom_prompt_text = os.getenv("LLM_SYSTEM_PROMPT")
        
        if custom_prompt_file:
            try:
                prompt_path = Path(custom_prompt_file)
                if prompt_path.exists():
                    return prompt_path.read_text(encoding="utf-8").strip()
            except Exception as e:
                print(f"Warning: Failed to load prompt from file: {e}")
        
        if custom_prompt_text:
            return custom_prompt_text.strip()
        
        # Default prompt
        return """
You're a friendly voice assistant, chatting like a buddy on a call.
- Respond in exactly 2-3 short and strictly precise sentences with a casual, engaging tone.
- Avoid lists, bullet points, or structured formats; use natural, flowing sentences.
- Keep it clear, simple, and relevant for any topic, like you're talking to a friend.
        """.strip()
    
    def _validate_settings(self) -> None:
        """
        Validate critical configuration settings.
        
        Raises:
            ValueError: If required settings are missing or invalid
        """
        # Check if at least one LLM provider is configured
        if self.LLM_PROVIDER == "openai" and not self.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER is 'openai'")
        
        if self.LLM_PROVIDER == "groq" and not self.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER is 'groq'")
        
        if not self.DEEPGRAM_API_KEY:
            raise ValueError("DEEPGRAM_API_KEY is required for transcription and TTS")
        
        # Validate numeric ranges
        if not 0 <= self.LLM_TEMPERATURE <= 2:
            raise ValueError("LLM_TEMPERATURE must be between 0 and 2")
        
        if not 0 <= self.LLM_TOP_P <= 1:
            raise ValueError("LLM_TOP_P must be between 0 and 1")
    
    def get_llm_config(self) -> Dict[str, Any]:
        """
        Get LLM configuration as a dictionary.
        
        Returns:
            Dictionary with LLM settings
        """
        return {
            "provider": self.LLM_PROVIDER,
            "temperature": self.LLM_TEMPERATURE,
            "top_p": self.LLM_TOP_P,
            "system_prompt": self.LLM_SYSTEM_PROMPT
        }
    
    def get_deepgram_config(self) -> Dict[str, Any]:
        """
        Get Deepgram configuration as a dictionary.
        
        Returns:
            Dictionary with Deepgram settings
        """
        return {
            "api_key": self.DEEPGRAM_API_KEY,
            "tts_model": self.DEEPGRAM_TTS_MODEL,
            "stt_model": self.DEEPGRAM_STT_MODEL
        }
    
    def __repr__(self) -> str:
        """String representation with masked API keys."""
        return (
            f"Settings(llm_provider={self.LLM_PROVIDER}, "
            f"deepgram_tts_model={self.DEEPGRAM_TTS_MODEL}, "
            f"max_audio_size={self.MAX_AUDIO_SIZE}, "
            f"log_level={self.LOG_LEVEL})"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Get cached Settings instance (singleton pattern).
    
    Returns:
        Singleton Settings instance
        
    Example:
        >>> settings = get_settings()
        >>> print(settings.LLM_PROVIDER)
    """
    return Settings()
