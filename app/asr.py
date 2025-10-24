import os
import queue
import sounddevice as sd
import numpy as np

from faster_whisper import WhisperModel
from typing import Dict
from app.config import ASR_MODEL_PATH, DEVICE
from logger_config import logger


model = WhisperModel(ASR_MODEL_PATH, device=DEVICE, local_files_only=False)
logger.info(f"Loaded ASR model from {ASR_MODEL_PATH} on device {DEVICE}")

audio_q = queue.Queue()


def callback(indata, frames, time, status):
    audio_q.put(indata.copy())


def stream_transcribe():
    with sd.InputStream(callback=callback, channels=1, samplerate=16000):
        buffer = np.zeros((0, 1))
        while True:
            while not audio_q.empty():
                chunk = audio_q.get()
                buffer = np.concatenate((buffer, chunk))
                if len(buffer) > 16000 * 3:  # 3 seconds chunk
                    segments, info = model.transcribe(buffer, language="ar")
                    text = " ".join([segment.text for segment in segments]).strip()
                    yield text
                    buffer = np.zeros((0, 1))
                    logger.info(f"Transcribed: {text} with confidence {float(getattr(info, "avg_logprob"))}")


# def transcribe_file(file_path: str, language: str = "ar") -> Dict:
#     """
#     Transcribe an audio file on disk using faster-whisper.
#     Returns a dict: {"text": "...", "confidence": 0.9}
#     """
#     # faster-whisper's transcribe accepts a path; it will handle decoding.
#     segments, info = MODEL.transcribe(file_path, language=language, beam_size=5)

#     # Join all segment texts into one string.
#     text = " ".join([segment.text for segment in segments]).strip()

#     # Try to get a confidence-like value from info
#     confidence = float(getattr(info, "avg_logprob", 0.9))

#     return {"text": text, "confidence": confidence}


if __name__ == "__main__":
    audio_path = r"D:\Projects\LLM\005_Voice_LLM_for_POS_Restaurant\data\audio_samples\sample.mp3"
    # result = transcribe_file(audio_path, language="ar")
    # print(result)