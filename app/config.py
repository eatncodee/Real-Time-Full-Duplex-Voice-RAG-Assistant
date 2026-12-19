from dotenv import load_dotenv
import os

load_dotenv()

class Settings:
    OPENAI_API_KEY = os.getenv("key")
    EMBEDDING_MODEL = "models/gemini-embedding-001"
    CHAT_MODEL = "gemini-2.5-flash"
    CHROMA_DB_PATH = "./chroma_db"
    COLLECTION_NAME = "docs"
    # Names match .env.example; the upper-case forms are accepted too.
    SARVAM_API_KEY = os.getenv("Sarvam_key") or os.getenv("SARVAM_API_KEY")
    CARTESIA_API_KEY = os.getenv("Cartesia_key") or os.getenv("CARTESIA_API_KEY")
    LIVEKIT_URL = os.getenv("LIVEKIT_URL")
    LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
    LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
    # Access, limits and spending (app/voice/access.py, app/services/usage.py). Prices: PRICE_* in .env.
    INVITE_CODES = os.getenv("INVITE_CODES")  # "alice:code-one,bob:code-two"; none set = voice API closed
    USAGE_DB_PATH = os.getenv("USAGE_DB_PATH", "./usage.db")
    SESSIONS_PER_DAY_PER_INVITE = int(os.getenv("SESSIONS_PER_DAY_PER_INVITE", "20"))
    MAX_SESSION_MINUTES = float(os.getenv("MAX_SESSION_MINUTES", "10"))
    DAILY_SPEND_CAP_USD = float(os.environ["DAILY_SPEND_CAP_USD"]) if os.getenv("DAILY_SPEND_CAP_USD") else None

settings = Settings()