import os


# model selection: path to local model or model name from Hugging Face
ASR_MODEL_PATH = os.getenv("WHISPER_MODEL", r"models\faster-whisper-medium")

# TTS model name or path
TTS_MODEL_PATH = os.getenv("TTS_MODEL", r"models\XTTS-v2")

# DEVICE will be "cuda" if CUDA_VISIBLE_DEVICES is set, otherwise "cpu"
DEVICE = os.getenv("WHISPER_DEVICE", "cuda" if os.getenv("CUDA_VISIBLE_DEVICES") else "cpu")

# Sample rate we prefer for ASR processing (Whisper likes 16000 or 48000)
ASR_SAMPLE_RATE = int(os.getenv("ASR_SAMPLE_RATE", "16000"))

# Temporary folder to store uploaded audio before transcription
TEMP_DIR = os.getenv("TEMP_DIR", "/tmp")

# Hugging Face API token, if needed for private models
HUGGINGFACE_API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN", "hf_token") 

# Models download directory
MODELS_DIR = os.getenv("MODELS_DIR", "models")

