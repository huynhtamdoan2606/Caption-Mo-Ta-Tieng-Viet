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

Tối ưu sát cấu hình train/test Kaggle nhất trên ZeroGPU:
  - ZeroGPU (CUDA): CLIP & Qwen2.5-1.5B nạp float16 (10-bit mantissa như Tesla T4),
    giữ RMSNorm, Projector và LoRA ở float32 (KHÔNG merge_and_unload xuống bf16),
    chạy attn_implementation="sdpa" + torch.autocast("cuda", dtype=torch.float16).
  - CPU dự phòng (khi hết quota ZeroGPU): tạo bản tối ưu bfloat16 đã gộp LoRA riêng
    (khởi tạo lười khi cần, tăng tốc decode CPU ~1.5-2x) và giữ CÙNG max_new_tokens
    với GPU (concise=96, natural=192, detailed=256) để độ dài mô tả tương đương Kaggle.
  - Tự tính và in mã SHA-256 + L2 norm của checkpoint lúc khởi động để đối chiếu.
"""
import gc
import hashlib
import inspect
import math
import os
import re
import threading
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

import gradio as gr
import peft
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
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
VISION_REVISION = os.environ.get("VISION_REVISION") or None
LLM_REVISION = os.environ.get("LLM_REVISION") or None
POOL_IMAGE_TOKENS = os.environ.get("POOL_IMAGE_TOKENS", "false").lower() == "true"

# Giữ đúng 100% prompt huấn luyện gốc trong train_captioner_2gpu.py để tránh lệch phân phối LoRA
TRAIN_PROMPT = os.environ.get(
    "CAPTION_PROMPT",
    "Mô tả hình ảnh bằng tiếng Việt, tập trung vào chủ thể, hành động và bối cảnh quan sát được:\\n",
)
PROMPT_BY_STYLE = {
    "natural": TRAIN_PROMPT,
    "detailed": TRAIN_PROMPT,
    "concise": TRAIN_PROMPT,
}

# Dùng CÙNG giới hạn token cho cả ZeroGPU và CPU dự phòng (detailed = 256 khớp Kaggle MAX_NEW_TOKENS)
MAX_TOKENS_BY_STYLE = {
    "concise": 96,
    "natural": 192,
    "detailed": 256,
}

LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _dtype_kwargs(fn, dtype) -> dict:
    """Tương thích cả transformers 4.x (torch_dtype) và transformers 5.x (dtype)."""
    params = inspect.signature(fn).parameters
    if "dtype" in params:
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def finalize_caption(text: str) -> str:
    """Cắt gọn phần đuôi dở câu CHỈ khi sinh chạm trần max_new_tokens."""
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
    def generate_caption(self, pixels, prompt_text: str, max_new_tokens: int = 256) -> str:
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
        token_ids = output_ids[0].detach().cpu()
        raw_text = self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        # Nếu model tự dừng bằng EOS trước trần token -> giữ nguyên văn giống Kaggle!
        if len(token_ids) >= max_new_tokens:
            return finalize_caption(raw_text)
        return raw_text


def _load_verified_lora(base_lm, merge_to_dtype=None):
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=LORA_TARGET_MODULES,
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
    lora_count = len(expected_lora)
    lora_norm = sum(v.float().norm().item() for v in adapter_state.values())
    del adapter_state, expected_lora
    gc.collect()

    if merge_to_dtype is not None:
        merged = peft_lm.merge_and_unload().to(dtype=merge_to_dtype).eval()
        del peft_lm
        gc.collect()
        return merged, lora_count, lora_norm

    peft_lm.eval()
    return peft_lm, lora_count, lora_norm


def load_models_on_cpu():
    """Nạp toàn bộ trọng số trên CPU trước khi khởi chạy Gradio (đúng chuẩn ZeroGPU)."""
    t0 = time.perf_counter()
    for req_file in ("projector.pt", "adapter_model.safetensors", "adapter_config.json"):
        if not (CHECKPOINT_DIR / req_file).is_file():
            raise FileNotFoundError(
                f"Thiếu tệp {req_file} trong thư mục {CHECKPOINT_DIR}. Hãy tải lên đúng thư mục checkpoint/."
            )

    checksums = {
        name: _sha256_file(CHECKPOINT_DIR / name)
        for name in ("adapter_config.json", "adapter_model.safetensors", "projector.pt")
    }
    print(
        f"[ENV] torch={torch.__version__} | transformers={transformers.__version__} | peft={peft.__version__}",
        flush=True,
    )
    for name, digest in checksums.items():
        print(f"[SHA256] {name}: {digest}", flush=True)
    print(
        f"[CFG] prompt={TRAIN_PROMPT!r} | pool_image_tokens={POOL_IMAGE_TOKENS} | max_tokens={MAX_TOKENS_BY_STYLE}",
        flush=True,
    )

    print("[1/4] Đang tải tokenizer & Qwen2.5-1.5B (float16 + sdpa, norm float32)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(LLM_ID, revision=LLM_REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_lm = AutoModelForCausalLM.from_pretrained(
        LLM_ID,
        revision=LLM_REVISION,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        **_dtype_kwargs(AutoModelForCausalLM.from_pretrained, torch.float16),
    )
    # Giữ RMSNorm/LayerNorm ở float32 như prepare_model_for_kbit_training trên Kaggle
    for mod_name, module in base_lm.named_modules():
        if "norm" in mod_name.lower():
            module.to(dtype=torch.float32)
    gc.collect()

    print("[2/4] Đang nạp LoRA adapter_model.safetensors (giữ float32, KHÔNG merge)...", flush=True)
    peft_lm, lora_count, lora_norm = _load_verified_lora(base_lm, merge_to_dtype=None)
    print(
        f"    -> Khớp 100% {lora_count}/{lora_count} tensor LoRA (L2 norm={lora_norm:.4f})!",
        flush=True,
    )

    print("[3/4] Đang tải CLIP ViT-L/14-336 (float16 khớp Tesla T4)...", flush=True)
    processor = CLIPImageProcessor.from_pretrained(VISION_ID, revision=VISION_REVISION)
    vision = CLIPVisionModel.from_pretrained(
        VISION_ID,
        revision=VISION_REVISION,
        low_cpu_mem_usage=True,
        **_dtype_kwargs(CLIPVisionModel.from_pretrained, torch.float16),
    ).to(dtype=torch.float16).eval()
    gc.collect()

    print("[4/4] Đang nạp MLP projector.pt (float32)...", flush=True)
    projector = nn.Sequential(
        nn.Linear(vision.config.hidden_size, 1536),
        nn.GELU(),
        nn.Linear(1536, peft_lm.config.hidden_size),
    ).to(dtype=torch.float32)
    projector.load_state_dict(
        torch.load(CHECKPOINT_DIR / "projector.pt", map_location="cpu", weights_only=True),
        strict=True,
    )
    projector.eval()
    proj_norm = sum(p.float().norm().item() for p in projector.parameters())
    gc.collect()

    elapsed = round(time.perf_counter() - t0, 1)
    print(
        f"[READY] Nạp xong trong {elapsed}s | projector_norm={proj_norm:.4f} — sẵn sàng ZeroGPU!",
        flush=True,
    )
    meta = {
        "checksums": checksums,
        "lora_count": lora_count,
        "lora_norm": round(lora_norm, 4),
        "projector_norm": round(proj_norm, 4),
    }
    return ImageCaptioner(
        vision, projector, peft_lm, tokenizer, pool_image_tokens=POOL_IMAGE_TOKENS
    ), processor, meta


MODEL, PROCESSOR, MODEL_META = load_models_on_cpu()

_CPU_MODEL = None
_CPU_LOCK = threading.Lock()


def _get_cpu_model():
    """Khởi tạo bản CPU tối ưu (bfloat16 đã gộp LoRA) chỉ khi hết hạn mức ZeroGPU.

    Lý do tách riêng:
      1. PyTorch CPU không hỗ trợ conv2d/matmul float16 tốt như CUDA; bfloat16 chạy nhanh
         trên CPU x86_64 (AVX512/AMX/oneDNN).
      2. Gộp LoRA (merge_and_unload) bỏ ~196 phép chiếu phụ mỗi token, tăng tốc CPU ~1.5-2x
         để vẫn sinh đủ 256 token tương đương GPU mà không bị timeout.
      3. Không làm thay đổi trọng số float16 + LoRA float32 của MODEL dùng cho ZeroGPU.
    """
    global _CPU_MODEL
    if _CPU_MODEL is not None:
        return _CPU_MODEL

    with _CPU_LOCK:
        if _CPU_MODEL is not None:
            return _CPU_MODEL

        cpu_threads = max(1, min(os.cpu_count() or 4, 8))
        torch.set_num_threads(cpu_threads)
        print(f"[CPU-FALLBACK] Khởi tạo bản bfloat16 gộp LoRA ({cpu_threads} threads)...", flush=True)
        t0 = time.perf_counter()

        try:
            cpu_base = AutoModelForCausalLM.from_pretrained(
                LLM_ID,
                revision=LLM_REVISION,
                attn_implementation="sdpa",
                low_cpu_mem_usage=True,
                local_files_only=True,
                **_dtype_kwargs(AutoModelForCausalLM.from_pretrained, torch.bfloat16),
            )
        except Exception:
            cpu_base = AutoModelForCausalLM.from_pretrained(
                LLM_ID,
                revision=LLM_REVISION,
                attn_implementation="sdpa",
                low_cpu_mem_usage=True,
                **_dtype_kwargs(AutoModelForCausalLM.from_pretrained, torch.bfloat16),
            )

        cpu_lm, _, _ = _load_verified_lora(cpu_base, merge_to_dtype=torch.bfloat16)
        del cpu_base
        gc.collect()

        try:
            cpu_vision = CLIPVisionModel.from_pretrained(
                VISION_ID,
                revision=VISION_REVISION,
                low_cpu_mem_usage=True,
                local_files_only=True,
                **_dtype_kwargs(CLIPVisionModel.from_pretrained, torch.bfloat16),
            ).to(dtype=torch.bfloat16).eval()
        except Exception:
            cpu_vision = CLIPVisionModel.from_pretrained(
                VISION_ID,
                revision=VISION_REVISION,
                low_cpu_mem_usage=True,
                **_dtype_kwargs(CLIPVisionModel.from_pretrained, torch.bfloat16),
            ).to(dtype=torch.bfloat16).eval()

        _CPU_MODEL = ImageCaptioner(
            cpu_vision,
            MODEL.projector,
            cpu_lm,
            MODEL.tokenizer,
            pool_image_tokens=POOL_IMAGE_TOKENS,
        )
        print(
            f"[CPU-FALLBACK] Sẵn sàng trong {round(time.perf_counter() - t0, 1)}s "
            f"(max_tokens={MAX_TOKENS_BY_STYLE})!",
            flush=True,
        )
        return _CPU_MODEL


def _preprocess_image(image: Image.Image):
    im = ImageOps.exif_transpose(image).convert("RGB")
    side = max(im.size)
    pad_color = tuple(round(x * 255) for x in PROCESSOR.image_mean)
    padded = Image.new("RGB", (side, side), pad_color)
    padded.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return PROCESSOR(images=[padded], return_tensors="pt").pixel_values


@spaces.GPU(duration=35)
def predict_caption(image: Image.Image, style: str = "natural") -> str:
    """Suy luận nhanh (~2-4 giây) bằng ZeroGPU ở float16 + LoRA/Norm/Projector float32."""
    if image is None:
        return "Vui lòng tải một hình ảnh lên."

    if not torch.cuda.is_available():
        return predict_caption_cpu(image, style)

    device = torch.device("cuda")
    # Giữ nguyên dtype riêng từng lớp (base fp16, norm/LoRA/projector fp32)
    MODEL.vision.to(device=device)
    MODEL.lm.to(device=device)
    MODEL.projector.to(device=device)

    pixels = _preprocess_image(image).to(device)
    prompt = PROMPT_BY_STYLE.get(style, PROMPT_BY_STYLE["natural"])
    max_tokens = MAX_TOKENS_BY_STYLE.get(style, 192)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        return MODEL.generate_caption(pixels, prompt_text=prompt, max_new_tokens=max_tokens)


def predict_caption_cpu(image: Image.Image, style: str = "natural") -> str:
    """Suy luận dự phòng 100% trên CPU — không tốn hạn mức ZeroGPU, CÙNG độ dài tối đa với GPU."""
    if image is None:
        return "Vui lòng tải một hình ảnh lên."

    cpu_model = _get_cpu_model()
    pixels = _preprocess_image(image).to(torch.device("cpu"))
    prompt = PROMPT_BY_STYLE.get(style, PROMPT_BY_STYLE["natural"])
    max_tokens = MAX_TOKENS_BY_STYLE.get(style, 192)

    with torch.inference_mode():
        return cpu_model.generate_caption(pixels, prompt_text=prompt, max_new_tokens=max_tokens)


_SHA_SUMMARY = (
    f"adapter_model: \`{MODEL_META['checksums']['adapter_model.safetensors'][:12]}…\` · "
    f"projector: \`{MODEL_META['checksums']['projector.pt'][:12]}…\` · "
    f"LoRA: {MODEL_META['lora_count']} tensors (norm={MODEL_META['lora_norm']})"
)

with gr.Blocks(title="ViệtCaption — CLIP ViT-L/14-336 + Qwen2.5-1.5B LoRA") as demo:
    gr.Markdown(
        "# ViệtCaption — CLIP ViT-L/14-336 + Qwen2.5-1.5B LoRA\\n"
        "Sinh mô tả ảnh tiếng Việt từ checkpoint đã huấn luyện. "
        "ZeroGPU chạy **float16 + LoRA/Norm/Projector float32 (không gộp)** sát cấu hình Kaggle; "
        "CPU dự phòng dùng **bfloat16 tối ưu** với **cùng độ dài tối đa 256 token**.\\n\\n"
        f"**Xác minh checkpoint:** {_SHA_SUMMARY}"
    )
    with gr.Row():
        with gr.Column():
            img_input = gr.Image(type="pil", label="Hình ảnh đầu vào")
            style_input = gr.Radio(
                ["natural", "detailed", "concise"],
                value="detailed",
                label="Phong cách mô tả (detailed = 256 token khớp Kaggle)",
            )
            with gr.Row():
                btn_gpu = gr.Button("Sinh mô tả (ZeroGPU nhanh)", variant="primary")
                btn_cpu = gr.Button("Sinh mô tả (CPU cùng độ dài)")
        with gr.Column():
            caption_output = gr.Textbox(label="Câu mô tả tiếng Việt", lines=6)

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
"""FastAPI Inference Server cho GPU CUDA (Kaggle / Colab / NVIDIA) — Khớp 100% pipeline QLoRA train/test.

Chạy trực tiếp với checkpoint đã huấn luyện (ví dụ: step-000021144-epoch-002-batch-000000):
  pip install fastapi uvicorn python-multipart torch transformers==4.51.3 peft==0.15.2 accelerate==1.6.0 bitsandbytes==0.46.1 safetensors==0.5.3 pillow
  CHECKPOINT_DIR=/path/to/step-000021144-epoch-002-batch-000000 uvicorn inference_api:app --host 0.0.0.0 --port 8000
"""
import hashlib
import io
import os
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)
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
# Giữ đúng 100% prompt huấn luyện gốc cho cả 3 chế độ để không lệch phân phối LoRA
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
    "concise": 96,
    "natural": 192,
    "detailed": 256,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finalize_caption(text: str) -> str:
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
    def generate_caption(self, pixels, prompt_text: str, max_new_tokens: int = 256) -> str:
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
        token_ids = output_ids[0].detach().cpu()
        raw_text = self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        if len(token_ids) >= max_new_tokens:
            return finalize_caption(raw_text)
        return raw_text


def load_captioner():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Mặc định float16 khớp Tesla T4 lúc train/test Kaggle
    dtype = torch.float16

    checksums = {
        name: sha256_file(CHECKPOINT_DIR / name)
        for name in ("adapter_config.json", "adapter_model.safetensors", "projector.pt")
        if (CHECKPOINT_DIR / name).is_file()
    }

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
        device_map={"": 0} if device.type == "cuda" else "auto",
        attn_implementation="sdpa",
    )
    base_lm = prepare_model_for_kbit_training(base_lm, use_gradient_checkpointing=False)
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    lm = get_peft_model(base_lm, lora_cfg)
    for p in lm.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    adapter_state = load_file(str(CHECKPOINT_DIR / "adapter_model.safetensors"), device="cpu")
    expected = get_peft_model_state_dict(lm)
    if set(adapter_state) != set(expected):
        raise ValueError("LoRA key mismatch với checkpoint.")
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

    return ImageCaptioner(vision, projector, lm, tokenizer), processor, device, dtype, checksums


app = FastAPI(title="ViệtCaption Inference API", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL, PROCESSOR, DEVICE, DTYPE, CHECKSUMS = None, None, None, torch.float16, {}


@app.on_event("startup")
def startup_event():
    global MODEL, PROCESSOR, DEVICE, DTYPE, CHECKSUMS
    MODEL, PROCESSOR, DEVICE, DTYPE, CHECKSUMS = load_captioner()


@app.get("/health")
def health():
    return {
        "status": "ready" if MODEL is not None else "loading",
        "device": str(DEVICE),
        "dtype": str(DTYPE),
        "checksums": CHECKSUMS,
    }


@app.post("/predict")
async def predict_caption(file: UploadFile = File(...), style: str = Form("detailed")):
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
    max_tokens = MAX_TOKENS_BY_STYLE.get(style, 256)

    t0 = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=DTYPE):
        caption = MODEL.generate_caption(
            pixels,
            prompt_text=prompt,
            max_new_tokens=max_tokens,
        )
    elapsed_ms = round((time.perf_counter() - t0) * 1000)

    return {
        "caption": caption,
        "style": style,
        "modelLabel": "CLIP ViT-L/14-336 + Qwen2.5-1.5B QLoRA 4-bit NF4 (step-21144)",
        "processingMs": elapsed_ms,
    }
`;
