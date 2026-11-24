export const HF_SPACES_DOCKERFILE = `FROM python:3.11-slim

WORKDIR /app

ENV HF_HOME=/tmp/huggingface \\
    TOKENIZERS_PARALLELISM=false \\
    CHECKPOINT_DIR=/app/checkpoint \\
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir --upgrade pip && \\
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY checkpoint ./checkpoint

EXPOSE 7860

CMD ["python", "app.py"]
`;

export const HF_SPACES_REQUIREMENTS = `transformers>=5.0.0
peft>=0.15.0
accelerate>=1.6.0
safetensors>=0.5.0
pillow>=10.4.0
`;

export const HF_SPACES_APP_PY = `#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ViệtCaption Server cho Hugging Face Spaces — Gradio SDK + ZeroGPU (Miễn phí 100%).

Cấu trúc thư mục trên Hugging Face Space (SDK = Gradio → Blank, Hardware = ZeroGPU Free):
  ├── app.py
  ├── requirements.txt
  └── checkpoint/
      ├── adapter_config.json
      ├── adapter_model.safetensors
      └── projector.pt

Space chạy giao diện Gradio và tự động mở API /gradio_api/call/predict để website ViệtCaption
kết nối trực tiếp (suy luận trên ZeroGPU H200 chỉ mất ~1–2 giây/ảnh).
"""
import gc
import inspect
import os
import re
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Tắt hf_xet để tải trọng số bằng HTTP stream gọn RAM
os.environ["HF_HUB_DISABLE_XET"] = "1"

# QUAN TRỌNG: import spaces phải nằm TRƯỚC torch / transformers trên ZeroGPU!
try:
    import spaces
except ImportError:
    class spaces:  # noqa: N801
        @staticmethod
        def GPU(duration=60):
            return lambda fn: fn

import math
import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from safetensors.torch import load_file
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPVisionModel,
)

CHECKPOINT_DIR = Path(os.environ.get("CHECKPOINT_DIR", "./checkpoint"))
VISION_ID = os.environ.get("VISION_MODEL_ID", "openai/clip-vit-large-patch14-336")
LLM_ID = os.environ.get("LLM_MODEL_ID", "Qwen/Qwen2.5-1.5B")
POOL_IMAGE_TOKENS = os.environ.get("POOL_IMAGE_TOKENS", "false").lower() == "true"

# Giữ đúng 100% prompt huấn luyện gốc trong train_captioner_continue.py để tránh lệch phân phối LoRA
TRAIN_PROMPT = os.environ.get(
    "CAPTION_PROMPT",
    "Mô tả hình ảnh bằng tiếng Việt, tập trung vào chủ thể, hành động và bối cảnh quan sát được:\\n",
)
PROMPT_BY_STYLE = {
    "natural": TRAIN_PROMPT,
    "detailed": TRAIN_PROMPT,
    "concise": TRAIN_PROMPT,
}

MAX_TOKENS_BY_STYLE = {
    "concise": 64,
    "natural": 128,
    "detailed": 224,
}


def finalize_caption(text: str) -> str:
    """Đảm bảo câu mô tả tiếng Việt kết thúc trọn câu, không bị cắt lưng chừng khi chạm giới hạn token."""
    cleaned = re.sub(r"\\s+", " ", text or "").strip()
    if not cleaned:
        return ""
    if re.search(r'[.!?…]["”’)]*$', cleaned):
        return cleaned
    matches = list(re.finditer(r'[.!?…]["”’)]*(?=\\s+|$)', cleaned))
    if matches:
        end_idx = matches[-1].end()
        candidate = cleaned[:end_idx].strip()
        if len(candidate) >= 25 or len(candidate) >= len(cleaned) * 0.35:
            return candidate
    cleaned = re.sub(r"[,;:\\-–—]+$", "", cleaned).strip()
    return f"{cleaned}." if cleaned else ""


class ImageCaptioner(nn.Module):
    def __init__(self, vision, projector, lm, tokenizer, vision_feature_layer=-2, pool_image_tokens=False):
        super().__init__()
        self.vision = vision
        self.projector = projector
        self.lm = lm
        self.tokenizer = tokenizer
        self.vision_feature_layer = vision_feature_layer
        self.pool_image_tokens = pool_image_tokens

    @torch.no_grad()
    def encode_image(self, pixels):
        vision_dtype = next(self.vision.parameters()).dtype
        out = self.vision(
            pixel_values=pixels.to(vision_dtype),
            output_hidden_states=True,
            return_dict=True,
        )
        features = out.hidden_states[self.vision_feature_layer][:, 1:]
        if self.pool_image_tokens:
            b, n, c = features.shape
            side = math.isqrt(n)
            if side * side != n:
                raise ValueError("Không thể pool token ảnh không có lưới vuông.")
            features = F.avg_pool2d(
                features.transpose(1, 2).reshape(b, c, side, side), 2
            ).flatten(2).transpose(1, 2)
        return self.projector(features.float())

    @torch.no_grad()
    def generate_caption(self, pixels, prompt_text: str, max_new_tokens: int = 80) -> str:
        image_features = self.encode_image(pixels)
        prompt_ids = self.tokenizer(
            prompt_text, add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(pixels.device)
        prompt_embeds = self.lm.get_input_embeddings()(prompt_ids)
        prefix = torch.cat((image_features.to(prompt_embeds.dtype), prompt_embeds), dim=1)
        mask = torch.ones(prefix.shape[:2], device=prefix.device, dtype=torch.long)
        output_ids = self.lm.generate(
            inputs_embeds=prefix,
            attention_mask=mask,
            use_cache=True,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        raw_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        return finalize_caption(raw_text)


def load_models_on_cpu():
    """Nạp toàn bộ trọng số trên CPU trước khi khởi chạy Gradio (đúng chuẩn ZeroGPU)."""
    t0 = time.perf_counter()
    for req_file in ("projector.pt", "adapter_model.safetensors"):
        if not (CHECKPOINT_DIR / req_file).is_file():
            raise FileNotFoundError(
                f"Thiếu tệp {req_file} trong thư mục {CHECKPOINT_DIR}. Hãy tải lên đúng thư mục checkpoint/."
            )

    model_dtype = torch.bfloat16

    print("[1/4] Đang tải tokenizer & Qwen2.5-1.5B (bfloat16 trên CPU)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(LLM_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_lm = AutoModelForCausalLM.from_pretrained(
        LLM_ID, dtype=model_dtype, low_cpu_mem_usage=True
    )
    gc.collect()

    print("[2/4] Đang nạp & gộp LoRA adapter_model.safetensors...", flush=True)
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_lm = get_peft_model(base_lm, lora_cfg)
    for param in peft_lm.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    adapter_state = load_file(str(CHECKPOINT_DIR / "adapter_model.safetensors"), device="cpu")
    expected_lora = get_peft_model_state_dict(peft_lm)
    if set(adapter_state) != set(expected_lora):
        missing = sorted(set(expected_lora) - set(adapter_state))[:5]
        extra = sorted(set(adapter_state) - set(expected_lora))[:5]
        raise ValueError(f"LoRA key mismatch! missing={missing}; extra={extra}")
    for key in expected_lora:
        if adapter_state[key].shape != expected_lora[key].shape:
            raise ValueError(f"LoRA shape mismatch: {key}")
    set_peft_model_state_dict(peft_lm, adapter_state)
    print(f"    -> Đã xác minh & nạp khớp 100% {len(expected_lora)}/{len(expected_lora)} tensor LoRA!", flush=True)
    del adapter_state, expected_lora
    gc.collect()

    merged_lm = peft_lm.merge_and_unload().to(dtype=model_dtype).eval()
    del peft_lm, base_lm
    gc.collect()

    print("[3/4] Đang tải CLIP ViT-L/14-336 (bfloat16 trên CPU)...", flush=True)
    processor = CLIPImageProcessor.from_pretrained(VISION_ID)
    vision = CLIPVisionModel.from_pretrained(
        VISION_ID, dtype=model_dtype, low_cpu_mem_usage=True
    ).to(dtype=model_dtype).eval()
    gc.collect()

    print("[4/4] Đang nạp MLP projector.pt...", flush=True)
    projector = nn.Sequential(
        nn.Linear(vision.config.hidden_size, 1536),
        nn.GELU(),
        nn.Linear(1536, merged_lm.config.hidden_size),
    ).to(dtype=torch.float32)
    projector.load_state_dict(
        torch.load(CHECKPOINT_DIR / "projector.pt", map_location="cpu", weights_only=True),
        strict=True,
    )
    projector.eval()
    gc.collect()

    elapsed = round(time.perf_counter() - t0, 1)
    print(f"[READY] Đã nạp xong mô hình trong {elapsed}s — sẵn sàng chạy ZeroGPU!", flush=True)
    return ImageCaptioner(
        vision, projector, merged_lm, tokenizer, pool_image_tokens=POOL_IMAGE_TOKENS
    ), processor


MODEL, PROCESSOR = load_models_on_cpu()

MAX_TOKENS_BY_STYLE_CPU = {
    "concise": 64,
    "natural": 120,
    "detailed": 160,
}


def _preprocess_image(image: Image.Image):
    im = ImageOps.exif_transpose(image).convert("RGB")
    side = max(im.size)
    pad_color = tuple(round(x * 255) for x in PROCESSOR.image_mean)
    padded = Image.new("RGB", (side, side), pad_color)
    padded.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return PROCESSOR(images=[padded], return_tensors="pt").pixel_values


@spaces.GPU(duration=15)
def predict_caption(image: Image.Image, style: str = "natural") -> str:
    """Suy luận siêu nhanh (~2 giây) bằng ZeroGPU miễn phí."""
    if image is None:
        return "Vui lòng tải một hình ảnh lên."

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL.vision.to(device=device, dtype=torch.bfloat16)
    MODEL.lm.to(device=device, dtype=torch.bfloat16)
    MODEL.projector.to(device=device, dtype=torch.float32)

    pixels = _preprocess_image(image).to(device)
    prompt = PROMPT_BY_STYLE.get(style, PROMPT_BY_STYLE["natural"])
    max_tokens = MAX_TOKENS_BY_STYLE.get(style, 192)

    return MODEL.generate_caption(pixels, prompt_text=prompt, max_new_tokens=max_tokens)


def predict_caption_cpu(image: Image.Image, style: str = "natural") -> str:
    """Suy luận dự phòng 100% trên CPU — KHÔNG tốn hạn mức ZeroGPU, chạy không giới hạn lượt."""
    if image is None:
        return "Vui lòng tải một hình ảnh lên."

    pixels = _preprocess_image(image).to(torch.device("cpu"))
    prompt = PROMPT_BY_STYLE.get(style, PROMPT_BY_STYLE["natural"])
    max_tokens = MAX_TOKENS_BY_STYLE_CPU.get(style, 120)

    with torch.inference_mode():
        return MODEL.generate_caption(pixels, prompt_text=prompt, max_new_tokens=max_tokens)


with gr.Blocks(title="ViệtCaption — CLIP ViT-L/14-336 + Qwen2.5-1.5B LoRA") as demo:
    gr.Markdown(
        "# ViệtCaption — CLIP ViT-L/14-336 + Qwen2.5-1.5B LoRA\\n"
        "Sinh mô tả ảnh tiếng Việt từ checkpoint đã huấn luyện. "
        "Tự động ưu tiên **ZeroGPU (~2 giây)** và dự phòng sang **CPU không giới hạn lượt** khi hết hạn mức GPU theo khung giờ."
    )
    with gr.Row():
        with gr.Column():
            img_input = gr.Image(type="pil", label="Hình ảnh đầu vào")
            style_input = gr.Radio(
                ["natural", "detailed", "concise"],
                value="natural",
                label="Phong cách mô tả",
            )
            with gr.Row():
                btn_gpu = gr.Button("Sinh mô tả (ZeroGPU nhanh)", variant="primary")
                btn_cpu = gr.Button("Sinh mô tả (CPU không giới hạn)")
        with gr.Column():
            caption_output = gr.Textbox(label="Câu mô tả tiếng Việt", lines=5)

    btn_gpu.click(
        fn=predict_caption,
        inputs=[img_input, style_input],
        outputs=caption_output,
        api_name="predict",
    )
    btn_cpu.click(
        fn=predict_caption_cpu,
        inputs=[img_input, style_input],
        outputs=caption_output,
        api_name="predict_cpu",
    )

if __name__ == "__main__":
    launch_kwargs = {}
    if "ssr_mode" in inspect.signature(demo.launch).parameters:
        launch_kwargs["ssr_mode"] = False
    demo.launch(**launch_kwargs)
`;

export const FASTAPI_INFERENCE_SCRIPT = `#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI Inference Server cho GPU (Kaggle / Colab / NVIDIA CUDA) - CLIP ViT-L/14-336 + MLP Projector + Qwen2.5-1.5B LoRA.

Chạy trực tiếp với checkpoint đã huấn luyện (ví dụ: step-000021144-epoch-002-batch-000000):
  pip install fastapi uvicorn python-multipart torch transformers peft bitsandbytes safetensors pillow
  CHECKPOINT_DIR=/path/to/step-000021144-epoch-002-batch-000000 uvicorn inference_api:app --host 0.0.0.0 --port 8000
"""
import io
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    CLIPImageProcessor,
    CLIPVisionModel,
)

CHECKPOINT_DIR = Path(os.environ.get("CHECKPOINT_DIR", "./step-000021144-epoch-002-batch-000000"))
VISION_ID = os.environ.get("VISION_MODEL_ID", "openai/clip-vit-large-patch14-336")
LLM_ID = os.environ.get("LLM_MODEL_ID", "Qwen/Qwen2.5-1.5B")
PROMPT_BY_STYLE = {
    "natural": "Mô tả hình ảnh bằng tiếng Việt, tập trung vào chủ thể, hành động và bối cảnh quan sát được:\\n",
    "detailed": "Mô tả chi tiết hình ảnh bằng tiếng Việt, nêu rõ chủ thể, hành động, trang phục, ánh sáng và bối cảnh xung quanh:\\n",
    "concise": "Mô tả ngắn gọn nội dung chính của hình ảnh bằng một câu tiếng Việt tự nhiên:\\n",
}


class ImageCaptioner(nn.Module):
    def __init__(self, vision, projector, lm, tokenizer, vision_feature_layer=-2):
        super().__init__()
        self.vision = vision
        self.projector = projector
        self.lm = lm
        self.tokenizer = tokenizer
        self.vision_feature_layer = vision_feature_layer

    @torch.no_grad()
    def encode_image(self, pixels):
        pixels = pixels.to(next(self.vision.parameters()).dtype)
        out = self.vision(pixel_values=pixels, output_hidden_states=True, return_dict=True)
        features = out.hidden_states[self.vision_feature_layer][:, 1:]
        return self.projector(features.float())

    @torch.no_grad()
    def generate_caption(self, pixels, prompt_text: str, max_new_tokens: int = 128) -> str:
        image_features = self.encode_image(pixels)
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids.to(pixels.device)
        prompt_embeds = self.lm.get_input_embeddings()(prompt_ids)
        prefix = torch.cat((image_features.to(prompt_embeds.dtype), prompt_embeds), dim=1)
        mask = torch.ones(prefix.shape[:2], device=prefix.device, dtype=torch.long)
        output_ids = self.lm.generate(
            inputs_embeds=prefix,
            attention_mask=mask,
            use_cache=True,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def load_captioner():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(LLM_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    processor = CLIPImageProcessor.from_pretrained(VISION_ID)
    vision = CLIPVisionModel.from_pretrained(VISION_ID, torch_dtype=dtype).to(device).eval()

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
    base_lm = AutoModelForCausalLM.from_pretrained(
        LLM_ID,
        quantization_config=bnb,
        torch_dtype=dtype,
        device_map="auto",
        attn_implementation="sdpa",
    )
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    lm = get_peft_model(base_lm, lora_cfg)
    adapter_state = load_file(str(CHECKPOINT_DIR / "adapter_model.safetensors"), device="cpu")
    set_peft_model_state_dict(lm, adapter_state)
    lm.eval()

    projector = nn.Sequential(
        nn.Linear(vision.config.hidden_size, 1536),
        nn.GELU(),
        nn.Linear(1536, lm.config.hidden_size),
    ).to(device=device, dtype=torch.float32)
    projector.load_state_dict(
        torch.load(CHECKPOINT_DIR / "projector.pt", map_location="cpu", weights_only=True),
        strict=True,
    )
    projector.eval()

    return ImageCaptioner(vision, projector, lm, tokenizer), processor, device


app = FastAPI(title="ViệtCaption Inference API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL, PROCESSOR, DEVICE = None, None, None


@app.on_event("startup")
def startup_event():
    global MODEL, PROCESSOR, DEVICE
    MODEL, PROCESSOR, DEVICE = load_captioner()


@app.get("/health")
def health():
    return {
        "status": "ready" if MODEL is not None else "loading",
        "device": str(DEVICE),
    }


@app.post("/predict")
async def predict_caption(file: UploadFile = File(...), style: str = Form("natural")):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Mô hình đang khởi tạo.")
    raw = await file.read()
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không thể đọc tệp ảnh: {exc}")

    side = max(im.size)
    pad_color = tuple(round(x * 255) for x in PROCESSOR.image_mean)
    padded = Image.new("RGB", (side, side), pad_color)
    padded.paste(im, ((side - im.width) // 2, (side - im.height) // 2))

    pixels = PROCESSOR(images=[padded], return_tensors="pt").pixel_values.to(DEVICE)
    prompt = PROMPT_BY_STYLE.get(style, PROMPT_BY_STYLE["natural"])

    max_tokens_map = {"concise": 96, "natural": 192, "detailed": 288}
    t0 = time.perf_counter()
    caption = MODEL.generate_caption(
        pixels,
        prompt_text=prompt,
        max_new_tokens=max_tokens_map.get(style, 192),
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000)

    return {
        "caption": caption,
        "style": style,
        "modelLabel": "CLIP ViT-L/14-336 + Qwen2.5-1.5B LoRA (step-21144)",
        "processingMs": elapsed_ms,
    }
`;
