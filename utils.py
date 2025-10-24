import torch

from app.config import HUGGINGFACE_API_TOKEN
from huggingface_hub import snapshot_download, login
from TTS.utils.manage import ModelManager
from TTS.api import TTS


# downlad model if not present
def download_model(model_id):
    ''' Download a TTS model from Hugging Face if not already present 
        TTS_model: "coqui/XTTS-v2"
        ASR_model: "faster-whisper-medium"
        Egyptian_TTS_model: "OmarSamir/EGTTS-V0.1"
    '''
    login(token=HUGGINGFACE_API_TOKEN)

    snapshot_download(model_id, local_dir=f"./models/{model_id}")


def list_tts_models():
    ''' List available TTS models from TTS library '''
    manager = ModelManager()
    print(manager.list_models())

def check_tts_model_langs() -> list:
    ''' Check languages supported by a TTS model '''
    tts = TTS('tts_models/multilingual/multi-dataset/xtts_v2')
    print(tts.languages)


def is_cuda_available() -> bool:
    ''' Check if CUDA is available '''
    print (torch.cuda.is_available())

if __name__ == "__main__":
    is_cuda_available()
    # download_model("OmarSamir/EGTTS-V0.1")

