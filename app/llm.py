from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, BitsAndBytesConfig
import torch
from threading import Thread
from logger_config import logger



model_id = "Qwen/Qwen2.5-1.5B-Instruct"
logger.info(f"Loading LLM model: {model_id}...")

tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_type="float16"
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    trust_remote_code=True,
    device_map="auto",      
    max_memory={            # memory hard limit per device
        0: "2900MB",        # GPU VRAM cap (leave headroom)
        "cpu": "12GiB"      # CPU fallback if GPU full
    }
)

logger.info(f"{model_id} model loaded successfully.")


def stream_llm_response(prompt: str):
    """Stream response token by token."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    generation_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=128,
        temperature=0.7,
        do_sample=True
    )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    for new_text in streamer:
        yield new_text