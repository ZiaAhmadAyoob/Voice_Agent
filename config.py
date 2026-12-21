import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LiveKit Configuration
    # livekit_url: str
    # livekit_api_key: str
    # livekit_api_secret: str

    # AWS Bedrock OpenAI-compatible endpoint
    openai_api_key: str
    openai_base_url: str
    openai_model: str

    # Document Ingestion
    docs_dir: str = "docs"
    ocr_enabled: bool = False

    # Embedding & Vector Store
    embedding_model: str = "all-MiniLM-L6-v2"
    qdrant_path: str = "./data/qdrant"
    collection_name: str = "agenticsense_knowledge"
    chunk_size: int = 500

    # Voice Configuration
    # stt_model: str = "deepgram/nova-3"
    # stt_language: str = "multi"
    # tts_model: str = "inworld/inworld-tts-2"
    # tts_voice: str = "Ashley"

    # Local SpeechRecognition (STT), Silero VAD & pyttsx3 (TTS) Configuration
    stt_language: str = "en-US"
    min_energy_threshold: int = 150
    pause_threshold_seconds: float = 1.0
    listen_timeout_seconds: int = 5
    vad_threshold: float = 0.5
    vad_min_speech_ms: int = 250
    vad_pre_roll_ms: int = 300
    tts_rate: int = 185
    tts_volume: float = 1.0


settings = Settings()

# Set environment variables for LiveKit
# os.environ.setdefault("LIVEKIT_URL", settings.livekit_url)
# os.environ.setdefault("LIVEKIT_API_KEY", settings.livekit_api_key)
# os.environ.setdefault("LIVEKIT_API_SECRET", settings.livekit_api_secret)
