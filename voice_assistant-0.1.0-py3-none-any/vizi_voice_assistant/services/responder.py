import os
import logging
from typing import Optional
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain.schema.messages import SystemMessage, HumanMessage
from langchain_core.language_models import BaseChatModel
from config import Settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

settings = Settings()

# Constants
DEFAULT_TEMPERATURE = 0.9
DEFAULT_TOP_P = 0.9
OPENAI_MODEL = "gpt-4o"
GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"


class Responsellm:
    """LLM response generator with support for multiple providers."""
    
    @staticmethod
    async def generate_response(transcript: str) -> Optional[str]:
        """
        Generate AI response from transcript using configured LLM provider.
        
        Args:
            transcript: User input text to process
            
        Returns:
            Generated response string or None if generation fails
        """
        if not transcript or not transcript.strip():
            logger.warning("Empty transcript provided")
            return None
        
        try:
            prompt = settings.LLM_SYSTEM_PROMPT
            logger.info(f"Generating response with prompt: {prompt[:100]}...")
            
            llm = Responsellm.get_llm_provider()
            messages = [
                SystemMessage(content=prompt),
                HumanMessage(content=transcript.strip())
            ]
            
            response = llm.invoke(messages)
            
            if not response or not response.content:
                logger.error("Empty response received from LLM")
                return None
                
            return response.content
            
        except ValueError as e:
            logger.error(f"Configuration error: {e}")
            return None
        except Exception as e:
            logger.error(f"Response generation error: {e}", exc_info=True)
            return None

    @staticmethod
    def get_llm_provider() -> BaseChatModel:
        """
        Get configured LLM provider instance.
        
        Returns:
            Configured LLM chat model
            
        Raises:
            ValueError: If provider is unsupported or API key is missing
        """
        provider = os.getenv("LLM_PROVIDER", "openai").split('#')[0].strip().lower()
        
        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not configured")
            
            return ChatOpenAI(
                api_key=api_key,
                model=OPENAI_MODEL,
                temperature=DEFAULT_TEMPERATURE,
                top_p=DEFAULT_TOP_P
            )
            
        elif provider == "groq":
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY not configured")
            
            return ChatGroq(
                api_key=api_key,
                model=GROQ_MODEL,
                temperature=DEFAULT_TEMPERATURE
            )
            
        else:
            raise ValueError(
                f"Unsupported LLM provider: '{provider}'. "
                f"Supported providers: 'openai', 'groq'"
            )
