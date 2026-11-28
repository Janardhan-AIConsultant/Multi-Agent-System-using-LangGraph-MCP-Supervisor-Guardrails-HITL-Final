"""Environment settings, loaded once from the process environment and .env.

Real environment variables take priority over values in .env.
"""

import os
from pathlib import Path

import certifi
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Use certifi's certificate bundle for outgoing HTTPS requests.
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

# Language model
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL")
# The Groq client appends /openai/v1 itself.
GROQ_BASE_URL = (
    os.getenv("GROQ_BASE_URL", "https://api.groq.com").rstrip("/").removesuffix("/openai/v1")
)
GROQ_TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", 0))
# A review round can exceed Groq's per-minute token limit; the client waits and retries.
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", 6))

# External tools
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
AVIATION_STACK_API_KEY = (
    os.getenv("AVIATION_STACK_API_KEY") or os.getenv("AVIATIONSTACK_API_KEY")
)
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
