import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_DIR = os.path.join(BASE_DIR, "db")

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)

# Configuration settings
EMBEDDING_MODEL = "all-MiniLM-L6-v2" # Local HuggingFace embeddings
LLM_MODEL = "llama3" # Local LLM via Ollama
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
