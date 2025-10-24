import os
import sounddevice as sd
import torch
import numpy as np

from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts, XttsAudioConfig, XttsArgs
from TTS.config.shared_configs import BaseDatasetConfig
from app.config import TTS_MODEL_PATH, DEVICE
from logger_config import logger



CONFIG_FILE_PATH = 'models\EGTTS-V0.1\config.json'
VOCAB_FILE_PATH = r'models\EGTTS-V0.1\vocab.json'
MODEL_DIR_PATH = 'models\EGTTS-V0.1'
SPEAKER_AUDIO_PATH = 'models\EGTTS-V0.1\speaker_reference.wav'

logger.info(f"Loading TTS model from {TTS_MODEL_PATH} on device {DEVICE}")

config = XttsConfig()
config.load_json(CONFIG_FILE_PATH)
model = Xtts.init_from_config(config)
model.load_checkpoint(config, checkpoint_dir=MODEL_DIR_PATH, vocab_path=VOCAB_FILE_PATH, eval=True)
model.cuda()

logger.info(f"TTS model loaded successfully.")

gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(audio_path=[SPEAKER_AUDIO_PATH])

def speak_streaming(text_stream: str) -> None:
    """Receive LLM tokens and speak while receiving them."""
    buffer = ""
    for chunk in text_stream:
        buffer += chunk
        # Speak when buffer has enough content
        if len(buffer) > 10 or chunk.endswith("."):
            wav =  model.inference(
            text= buffer,
            language="ar",
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding
)
            audio = np.array(wav["wav"]) if isinstance(wav, dict) else np.array(wav)

            sd.play(audio, samplerate=22050)
            buffer = ""



def synthesize_text(text: str) -> str:
    """
    Synthesize speech from text using TTS model.
    Returns path to the generated audio file.
    """
    # wav = model.synthesize(text=text, config=config, language='ar')
    wav = model.inference(
    text,
    "ar",
    gpt_cond_latent,
    speaker_embedding,
)
    
    audio = np.array(wav["wav"]) if isinstance(wav, dict) else np.array(wav)

    return config, audio


if __name__ == "__main__":
    outputs = synthesize_text("أهلاً بك في مطعمنا")
    sd.play(outputs, samplerate=config.audio.sample_rate)
    sd.wait()