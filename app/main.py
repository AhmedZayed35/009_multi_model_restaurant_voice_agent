import arabic_reshaper
import sounddevice as sd
import torch
import torchaudio

from app.asr import transcribe_file
from bidi.algorithm import get_display
from app.tts import synthesize_text
from fastapi import FastAPI, WebSocket
from app.asr import stream_transcribe
from app.llm import stream_llm_response
from app.tts import speak_streaming
import asyncio

app = FastAPI()

@app.websocket("/voice")
async def voice_endpoint(ws: WebSocket):
    await ws.accept()
    asr_stream = stream_transcribe()

    for user_text in asr_stream:
        # Stream response tokens
        llm_stream = stream_llm_response(f"الزبون قال: {user_text}\nرد بطريقة ودودة:")
        speak_streaming(llm_stream)
        await ws.send_text(f"LLM replied to: {user_text}")

# if __name__ == "__main__": 
#     # audio_path = r"D:\Projects\LLM\005_Voice_LLM_for_POS_Restaurant\data\audio_samples\sample.mp3"
#     # result = transcribe_file(audio_path, language="ar")
#     # reshaped_text = arabic_reshaper.reshape(result["text"])
#     # bidi_text = get_display(reshaped_text)
#     # print("Transcription:", bidi_text)
#     config, outputs = synthesize_text("أهلا في مطعمنا")
#     sd.play(outputs, samplerate=config.audio.sample_rate)
#     sd.wait()
