"""
Configuration manager for the multi-agent workflow.
Centralizes all LLM and embedding service settings.
"""
import os


class Config:
    """Configuration manager for the multi-agent workflow."""

    # ==========================================================================
    # Primary LLM Configuration (for main reasoning/planning)
    # ==========================================================================
    LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://69.48.159.10:30000/v1")
    LLM_API_KEY = os.getenv("LLM_API_KEY", "not-needed")
    LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.1-70b")
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_TOP_P = float(os.getenv("LLM_TOP_P", "0.95"))
    LLM_PRESENCE_PENALTY = float(os.getenv("LLM_PRESENCE_PENALTY", "1.1"))
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "10000"))
    LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "600.0"))

    # ==========================================================================
    # Embedding Configuration
    # ==========================================================================
    EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "http://69.48.159.10:30001/v1")
    EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "not-needed")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "Nexus-bge-m3-opensearch-embeddings")

    # ==========================================================================
    # Summary Model Configuration (for webpage summarization)
    # Falls back to primary LLM if not specified
    # ==========================================================================
    SUMMARY_MODEL_BASE_URL = os.getenv("SUMMARY_MODEL_BASE_URL", os.getenv("LLM_BASE_URL", "http://69.48.159.10:30000/v1"))
    SUMMARY_MODEL_API_KEY = os.getenv("SUMMARY_MODEL_API_KEY", os.getenv("LLM_API_KEY", "not-needed"))
    SUMMARY_MODEL_NAME = os.getenv("SUMMARY_MODEL_NAME", os.getenv("LLM_MODEL", "llama-3.1-70b"))

    # ==========================================================================
    # Video/Audio Analysis Model Configuration
    # Falls back to primary LLM if not specified
    # ==========================================================================
    VIDEO_MODEL_BASE_URL = os.getenv("VIDEO_MODEL_BASE_URL", os.getenv("LLM_BASE_URL", "http://69.48.159.10:30000/v1"))
    VIDEO_MODEL_API_KEY = os.getenv("VIDEO_MODEL_API_KEY", os.getenv("LLM_API_KEY", "not-needed"))
    VIDEO_MODEL_NAME = os.getenv("VIDEO_MODEL_NAME", os.getenv("LLM_MODEL", "llama-3.1-70b"))
    VIDEO_ANALYSIS_MODEL_NAME = os.getenv("VIDEO_ANALYSIS_MODEL_NAME", os.getenv("LLM_MODEL", "llama-3.1-70b"))

    # ==========================================================================
    # Legacy Environment Variable Support (for backward compatibility)
    # ==========================================================================
    @classmethod
    def get_llm_config(cls):
        """Get the primary LLM configuration as a dictionary."""
        return {
            "base_url": cls.LLM_BASE_URL,
            "api_key": cls.LLM_API_KEY,
            "model": cls.LLM_MODEL,
            "temperature": cls.LLM_TEMPERATURE,
            "top_p": cls.LLM_TOP_P,
            "presence_penalty": cls.LLM_PRESENCE_PENALTY,
            "max_tokens": cls.LLM_MAX_TOKENS,
            "timeout": cls.LLM_TIMEOUT,
        }

    @classmethod
    def get_embedding_config(cls):
        """Get the embedding configuration as a dictionary."""
        return {
            "base_url": cls.EMBEDDING_BASE_URL,
            "api_key": cls.EMBEDDING_API_KEY,
            "model": cls.EMBEDDING_MODEL,
        }

    @classmethod
    def get_summary_config(cls):
        """Get the summary model configuration as a dictionary."""
        return {
            "base_url": cls.SUMMARY_MODEL_BASE_URL,
            "api_key": cls.SUMMARY_MODEL_API_KEY,
            "model": cls.SUMMARY_MODEL_NAME,
        }

    @classmethod
    def get_video_config(cls):
        """Get the video analysis model configuration as a dictionary."""
        return {
            "base_url": cls.VIDEO_MODEL_BASE_URL,
            "api_key": cls.VIDEO_MODEL_API_KEY,
            "video_model": cls.VIDEO_MODEL_NAME,
            "analysis_model": cls.VIDEO_ANALYSIS_MODEL_NAME,
        }


# Create a singleton instance for easy access
config = Config()
