#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fine-tune Vietnamese image captioner v5.1 from an existing .ckpt bundle with 2-GPU DDP.

This starts a NEW fine-tuning run from the best available old checkpoint. It does NOT resume
an old v5.1 optimizer/scheduler position. Dataset split and tokenized captions come from the
bundle's dataset_manifest.json.gz; image files must still be added as a Kaggle Input.
"""
import os, sys, json, gzip, zipfile, hashlib, shutil, argparse, random, math, time
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from PIL import Image, ImageOps
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, AutoModel, AutoImageProcessor,
    CLIPVisionModel, CLIPImageProcessor, BitsAndBytesConfig,
)
from transformers import get_linear_schedule_with_warmup
from peft import (
    LoraConfig, get_peft_model, prepare_model_for_kbit_training,
    get_peft_model_state_dict, set_peft_model_state_dict,
)
from safetensors.torch import load_file, save_file


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Đường dẫn bundle .ckpt/.zip hoặc thư mục đã giải nén")
    p.add_argument("--coco-root", default="", help="Thư mục chứa train2017; để trống để tự tìm trong /kaggle/input")
    p.add_argument("--output-dir", default="/kaggle/working/vi_caption_2gpu")
    p.add_argument("--epochs", type=int, default=1, help="Số epoch fine-tune mới; bắt đầu 1 để kiểm thử")
    p.add_argument("--batch-size", type=int, default=1, help="Batch trên MỖI GPU")
    p.add_argument("--grad-accum", type=int, default=16, help="Effective batch ~ batch-size * số GPU * grad-accum")
    p.add_argument("--lr-projector", type=float, default=5e-5)
    p.add_argument("--lr-lora", type=float, default=5e-5)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--save-every-steps", type=int, default=200)
    p.add_argument("--val-images", type=int, default=128)
    p.add_argument("--max-train-images", type=int, default=0, help="0=toàn bộ split train; số dương để smoke test")
    p.add_argument("--resume", action="store_true", help="Resume từ latest.json trong output-dir")
    p.add_argument("--resume-from", default="", help="Thư mục checkpoint fine-tune có training_state.pt")
    p.add_argument("--max-runtime-hours", type=float, default=9.5, help="Lưu checkpoint rồi dừng an toàn sau số giờ này; 0=tắt")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def rank_info():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("Không thấy CUDA. Bật GPU trong Kaggle Settings.")
    if world_size > torch.cuda.device_count():
        raise RuntimeError(f"torchrun yêu cầu {world_size} GPU nhưng chỉ thấy {torch.cuda.device_count()}.")
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    return rank, local_rank, world_size, torch.device("cuda", local_rank)


def is_main(rank): return rank == 0

def barrier(world_size):
    if world_size > 1: dist.barrier()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def safe_extract_bundle(src, destination):
    src, destination = Path(src), Path(destination)
    if src.is_dir(): return src
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as z:
        root = destination.resolve()
        for item in z.infolist():
            target = (destination / item.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError("Đường dẫn không an toàn trong bundle checkpoint.")
        z.extractall(destination)
    return destination


def find_bundle_root(path):
    path = Path(path)
    if (path / "run_state.json").exists(): return path
    matches = list(path.rglob("run_state.json"))
    if not matches: raise FileNotFoundError("Không tìm thấy run_state.json trong bundle checkpoint.")
    return matches[0].parent


def resolve_coco_root(given=""):
    candidates = [given] if given else []
    candidates += [
        "/kaggle/input/coco-2017-dataset/coco2017",
        "/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017",
        "/kaggle/input/coco-2017-dataset",
    ]
    for c in candidates:
        if c and (Path(c) / "train2017").is_dir(): return Path(c)
    for root, dirs, files in os.walk("/kaggle/input"):
        if "train2017" in dirs: return Path(root)
        dirs[:] = [d for d in dirs if d not in {"checkpoints", ".cache"}]
    raise FileNotFoundError("Không tìm thấy COCO root. Add COCO Input hoặc truyền --coco-root /path/to/coco2017.")


def load_manifest(bundle_root):
    path = bundle_root / "dataset_manifest.json.gz"
    if not path.is_file(): raise FileNotFoundError("Bundle không có dataset_manifest.json.gz; cần bundle xuất từ notebook v5.1.")
    with gzip.open(path, "rt", encoding="utf-8") as f: manifest = json.load(f)
    return manifest


def best_checkpoint_dir(bundle_root, run_state):
    pointers = run_state.get("pointers", {})
    rel = pointers.get("best_by_stage", {}).get("stage2") or pointers.get("latest") or pointers.get("previous")
    if not rel: raise FileNotFoundError("run_state không trỏ tới checkpoint. Dùng bundle đã có ít nhất một checkpoint hoàn chỉnh.")
    folder = (bundle_root / rel).resolve()
    if not folder.is_dir(): raise FileNotFoundError(f"Không tìm thấy checkpoint được trỏ tới: {folder}")
    for name in ("projector.pt", "adapter_model.safetensors"):
        if not (folder / name).is_file(): raise FileNotFoundError(f"Checkpoint thiếu {name}")
    return folder


class CaptionDataset(Dataset):
    def __init__(self, ids, records, coco_root, image_processor, style="full"):
        self.ids, self.records, self.coco_root = list(ids), records, Path(coco_root)
        self.image_processor, self.style = image_processor, style
    def __len__(self): return len(self.ids)
    def __getitem__(self, idx):
        key = self.ids[idx]; row = self.records[key]
        path = self.coco_root / row["image_rel"]
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            side = max(im.size)
            color = tuple(round(x * 255) for x in self.image_processor.image_mean)
            padded = Image.new("RGB", (side, side), color)
            padded.paste(im, ((side-im.width)//2, (side-im.height)//2))
        tokens = row.get("tokens_" + self.style)
        if tokens is None: raise KeyError(f"Manifest không có tokens_{self.style} cho {key}")
        return padded, tokens, key


def make_collate(image_processor, pad_id):
    def collate(items):
        images, token_lists, keys = zip(*items)
        pixels = image_processor(images=list(images), return_tensors="pt").pixel_values
        max_len = max(len(x) for x in token_lists)
        ids = torch.full((len(items), max_len), pad_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, tokens in enumerate(token_lists):
            ids[i, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
            mask[i, :len(tokens)] = 1
        return {"pixel_values": pixels, "caption_ids": ids, "caption_attn": mask,
                "num_targets": int(mask.sum()), "image_ids": list(keys)}
    return collate


def move_batch(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


class ImageCaptioner(nn.Module):
    def __init__(self, vision, projector, lm, prompt_ids, vision_feature_layer=-2,
                 vision_backend="clip", pool_image_tokens=False, eos_id=2, pad_id=2):
        super().__init__()
        self.vision, self.projector, self.lm = vision, projector, lm
        self.prompt_ids = prompt_ids
        self.vision_feature_layer = vision_feature_layer
        self.vision_backend = vision_backend
        self.pool_image_tokens = pool_image_tokens
        self.eos_id, self.pad_id = eos_id, pad_id
    def train(self, mode=True):
        super().train(mode)
        self.vision.eval()
        return self
    def encode_image(self, pixels):
        with torch.no_grad():
            pixels = pixels.to(next(self.vision.parameters()).dtype)
            out = self.vision(pixel_values=pixels, output_hidden_states=True, return_dict=True)
            features = out.hidden_states[self.vision_feature_layer]
            if self.vision_backend == "clip": features = features[:, 1:]
            if self.pool_image_tokens:
                b, n, c = features.shape; side = math.isqrt(n)
                if side * side != n: raise ValueError("Không thể pool token ảnh không có lưới vuông.")
                features = F.avg_pool2d(features.transpose(1, 2).reshape(b, c, side, side), 2).flatten(2).transpose(1, 2)
        return self.projector(features.float())
    def prefix_embeddings(self, pixels):
        image_features = self.encode_image(pixels)
        ids = torch.tensor(self.prompt_ids, dtype=torch.long, device=pixels.device).expand(pixels.shape[0], -1)
        prompt = self.lm.get_input_embeddings()(ids)
        return torch.cat((image_features.to(prompt.dtype), prompt), dim=1)
    def forward(self, pixel_values, caption_ids, caption_attn, **unused):
        prefix = self.prefix_embeddings(pixel_values)
        caption_embeds = self.lm.get_input_embeddings()(caption_ids)
        inputs = torch.cat((prefix, caption_embeds), dim=1)
        mask = torch.cat((torch.ones(prefix.shape[:2], device=inputs.device, dtype=torch.long), caption_attn), dim=1)
        out = self.lm(inputs_embeds=inputs, attention_mask=mask, use_cache=False,
                      logits_to_keep=caption_ids.shape[1] + 1, return_dict=True)
        logits = out.logits[:, :-1, :].contiguous()
        labels = caption_ids.masked_fill(caption_attn == 0, -100).to(logits.device)
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
    @torch.no_grad()
    def generate(self, pixels, max_new_tokens=128):
        prefix = self.prefix_embeddings(pixels)
        mask = torch.ones(prefix.shape[:2], device=prefix.device, dtype=torch.long)
        ids = self.lm.generate(inputs_embeds=prefix, attention_mask=mask, use_cache=True,
            max_new_tokens=max_new_tokens, num_beams=1, do_sample=False,
            repetition_penalty=1.05, pad_token_id=self.pad_id, eos_token_id=self.eos_id)
        return ids


def load_model(bundle_root, run_state, checkpoint_dir, local_rank, device):
    cfg = run_state.get("config", {})
    revisions = run_state.get("model_revisions", {})
    backend = cfg.get("vision_backend", "clip")
    vision_id = ("openai/clip-vit-large-patch14-336" if backend == "clip" else "google/siglip2-so400m-patch14-384")
    llm_id = cfg.get("llm_model_id", "Qwen/Qwen2.5-1.5B")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(llm_id, revision=revisions.get("llm"))
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id
    prompt = cfg.get("prompt", "Mô tả hình ảnh bằng tiếng Việt, tập trung vào chủ thể, hành động và bối cảnh quan sát được:\n")
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids

    if backend == "clip":
        processor = CLIPImageProcessor.from_pretrained(vision_id, revision=revisions.get("vision"))
        vision = CLIPVisionModel.from_pretrained(vision_id, revision=revisions.get("vision"), torch_dtype=dtype)
    else:
        processor = AutoImageProcessor.from_pretrained(vision_id, revision=revisions.get("vision"))
        full_vision = AutoModel.from_pretrained(vision_id, revision=revisions.get("vision"), torch_dtype=dtype)
        vision = full_vision.vision_model
        del full_vision
    vision = vision.to(device).requires_grad_(False).eval()

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(llm_id, revision=revisions.get("llm"),
        quantization_config=bnb, torch_dtype=dtype, device_map={"": local_rank}, attn_implementation="sdpa")
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_cfg = LoraConfig(r=int(cfg.get("lora_r", 32)), lora_alpha=int(cfg.get("lora_alpha", 64)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM")
    lm = get_peft_model(base, lora_cfg)
    lm.config.use_cache = False
    for p in lm.parameters():
        if p.requires_grad: p.data = p.data.float()

    exp = cfg.get("experiment", "proposed")
    if exp == "B0": projector = nn.Linear(vision.config.hidden_size, lm.config.hidden_size)
    else: projector = nn.Sequential(nn.Linear(vision.config.hidden_size, 1536), nn.GELU(), nn.Linear(1536, lm.config.hidden_size))
    projector = projector.to(device=device, dtype=torch.float32)
    model = ImageCaptioner(vision, projector, lm, prompt_ids,
        vision_feature_layer=int(cfg.get("vision_feature_layer", -2)), vision_backend=backend,
        pool_image_tokens=bool(cfg.get("pool_image_tokens", False)), eos_id=eos_id, pad_id=pad_id)

    projector_state = torch.load(checkpoint_dir / "projector.pt", map_location="cpu", weights_only=True)
    model.projector.load_state_dict(projector_state, strict=True)
    adapter = load_file(str(checkpoint_dir / "adapter_model.safetensors"), device="cpu")
    expected = get_peft_model_state_dict(model.lm)
    if set(adapter) != set(expected):
        missing = sorted(set(expected) - set(adapter))[:5]; extra = sorted(set(adapter) - set(expected))[:5]
        raise ValueError(f"LoRA key mismatch. missing={missing}; extra={extra}. Kiểm tra đúng checkpoint/config.")
    for key in expected:
        if adapter[key].shape != expected[key].shape: raise ValueError(f"Shape LoRA không khớp: {key}")
    set_peft_model_state_dict(model.lm, adapter)
    return model, tokenizer, processor, dtype, cfg, revisions


def load_weights_from_finetune(model, checkpoint_dir):
    model.projector.load_state_dict(torch.load(checkpoint_dir / "projector.pt", map_location="cpu", weights_only=True), strict=True)
    adapter = load_file(str(checkpoint_dir / "adapter_model.safetensors"), device="cpu")
    set_peft_model_state_dict(model.lm, adapter)


def save_checkpoint(output_dir, model, optimizer, scheduler, scaler, epoch, next_batch, global_step,
                    best_val, is_best, rank, metadata):
    if rank != 0: return
    output_dir = Path(output_dir); ckroot = output_dir / "checkpoints"; ckroot.mkdir(parents=True, exist_ok=True)
    name = f"step-{global_step:09d}-epoch-{epoch:03d}-batch-{next_batch:06d}"
    dest = ckroot / name
    if dest.exists(): shutil.rmtree(dest)
    tmp = ckroot / (name + ".writing"); tmp.mkdir()
    torch.save({k: v.detach().cpu() for k, v in model.projector.state_dict().items()}, tmp / "projector.pt")
    adapter = {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(model.lm).items()}
    save_file(adapter, str(tmp / "adapter_model.safetensors"))
    model.lm.peft_config["default"].save_pretrained(tmp)
    state = {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(), "epoch": epoch, "next_batch": next_batch,
        "global_step": global_step, "best_val": best_val, "metadata": metadata}
    torch.save(state, tmp / "training_state.pt")
    hashes = {p.name: sha256_file(p) for p in tmp.iterdir() if p.is_file()}
    atomic_json(tmp / "checksums.json", hashes)
    os.replace(tmp, dest)
    atomic_json(output_dir / "latest.json", {"checkpoint": str(dest.relative_to(output_dir)), "best_checkpoint": metadata.get("best_checkpoint", "")})
    if is_best:
        atomic_json(output_dir / "best.json", {"checkpoint": str(dest.relative_to(output_dir)), "val_loss": best_val})
    print(f"[SAVE] {dest}", flush=True)


def load_finetune_checkpoint(folder, model, optimizer, scheduler, scaler):
    folder = Path(folder)
    for name in ("projector.pt", "adapter_model.safetensors", "training_state.pt"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Checkpoint resume thiếu {name}: {folder}")
    load_weights_from_finetune(model, folder)
    state = torch.load(folder / "training_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    return int(state["epoch"]), int(state["next_batch"]), int(state["global_step"]), float(state.get("best_val", float("inf")))


def load_finetune_state(output_dir, model, optimizer, scheduler, scaler, device):
    output_dir = Path(output_dir)
    pointer = output_dir / "latest.json"
    if not pointer.is_file():
        raise FileNotFoundError("--resume được bật nhưng chưa có latest.json trong output-dir")
    info = json.loads(pointer.read_text(encoding="utf-8"))
    return load_finetune_checkpoint(output_dir / info["checkpoint"], model, optimizer, scheduler, scaler)


@torch.no_grad()
def validation_loss(model, dataset, collate_fn, device, dtype, limit):
    model.eval(); total_loss, total_tokens = 0.0, 0
    count = min(len(dataset), limit)
    for i in range(count):
        batch = move_batch(collate_fn([dataset[i]]), device)
        with torch.autocast("cuda", dtype=dtype): loss = model(**batch)
        n = int(batch["num_targets"])
        total_loss += float(loss) * n; total_tokens += n
    model.train()
    return total_loss / max(1, total_tokens)


def main():
    args = parse_args()
    rank, local_rank, world_size, device = rank_info()
    torch.manual_seed(args.seed + rank); np.random.seed(args.seed + rank); random.seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    bundle_cache = Path("/kaggle/working/checkpoint_bundle_extracted")
    if is_main(rank):
        src = Path(args.checkpoint)
        if not src.exists(): raise FileNotFoundError(f"Không thấy --checkpoint: {src}")
        if src.is_dir(): bundle_root = src
        else:
            if bundle_cache.exists(): shutil.rmtree(bundle_cache)
            safe_extract_bundle(src, bundle_cache)
            bundle_root = find_bundle_root(bundle_cache)
        atomic_json(output_dir / "bundle_root.json", {"path": str(bundle_root)})
    barrier(world_size)
    bundle_root = Path(json.loads((output_dir / "bundle_root.json").read_text(encoding="utf-8"))["path"])
    run_state = json.loads((bundle_root / "run_state.json").read_text(encoding="utf-8"))
    manifest = load_manifest(bundle_root)
    old_ckpt = best_checkpoint_dir(bundle_root, run_state)
    coco_root = resolve_coco_root(args.coco_root)
    if is_main(rank):
        print("GPUs:", world_size, "| device:", torch.cuda.get_device_name(local_rank), flush=True)
        print("Bundle:", bundle_root, "| checkpoint cũ:", old_ckpt, flush=True)
        print("COCO:", coco_root, "| train trong manifest:", len(manifest["splits"]["train"]), flush=True)

    model, tokenizer, processor, dtype, cfg, revisions = load_model(bundle_root, run_state, old_ckpt, local_rank, device)
    pad_id = tokenizer.pad_token_id
    collate_fn = make_collate(processor, pad_id)
    records = manifest["records"]
    train_ids = list(manifest["splits"]["train"])
    val_ids = list(manifest["splits"]["val"])
    if args.max_train_images > 0: train_ids = train_ids[:args.max_train_images]
    for key in train_ids[:3]:
        if not (coco_root / records[key]["image_rel"]).is_file():
            raise FileNotFoundError(f"Ảnh trong manifest không tồn tại: {coco_root / records[key]['image_rel']}")
    train_ds = CaptionDataset(train_ids, records, coco_root, processor, "full")
    val_ds = CaptionDataset(val_ids[:args.val_images], records, coco_root, processor, "full")
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed, drop_last=False)
    loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers,
        pin_memory=True, persistent_workers=(args.num_workers > 0), collate_fn=collate_fn)

    # Fine-tune projector + LoRA from the old best checkpoint. Frozen CLIP and quantized base Qwen.
    trainable = [p for p in model.projector.parameters() if p.requires_grad]
    trainable += [p for p in model.lm.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": list(model.projector.parameters()), "lr": args.lr_projector},
        {"params": [p for p in model.lm.parameters() if p.requires_grad], "lr": args.lr_lora},
    ], weight_decay=0.01)
    total_updates = max(1, math.ceil(len(loader) / args.grad_accum) * args.epochs)
    warmup = max(1, int(total_updates * 0.03))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_updates)
    use_scaler = dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if args.resume and args.resume_from:
        raise ValueError("Chỉ dùng một trong --resume hoặc --resume-from.")
    start_epoch, resume_batch, global_step, best_val = 0, 0, 0, float("inf")
    if args.resume_from:
        start_epoch, resume_batch, global_step, best_val = load_finetune_checkpoint(args.resume_from, model, optimizer, scheduler, scaler)
        if is_main(rank): print(f"RESUME FROM: {args.resume_from} | epoch={start_epoch}, next_batch={resume_batch}, step={global_step}, best_val={best_val}", flush=True)
    elif args.resume:
        start_epoch, resume_batch, global_step, best_val = load_finetune_state(output_dir, model, optimizer, scheduler, scaler, device)
        if is_main(rank): print(f"RESUME fine-tune: epoch={start_epoch}, batch={resume_batch}, step={global_step}, best_val={best_val}", flush=True)

    ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False) if world_size > 1 else model
    if is_main(rank):
        print(f"Train images={len(train_ds)} | val images={len(val_ds)} | batch/GPU={args.batch_size} | accum={args.grad_accum} | effective batch≈{args.batch_size*world_size*args.grad_accum}", flush=True)
        print("Dtype:", dtype, "| trainable params:", sum(p.numel() for p in trainable), flush=True)

    run_started_at = time.monotonic()
    runtime_limit_seconds = args.max_runtime_hours * 3600 if args.max_runtime_hours > 0 else float("inf")
    stop_for_runtime = False

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        ddp_model.train()
        epoch_start_batch = resume_batch if epoch == start_epoch else 0
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(loader)
        for batch_idx, raw_batch in enumerate(loader):
            if batch_idx < epoch_start_batch: continue
            batch = move_batch(raw_batch, device)
            step_in_epoch = batch_idx - epoch_start_batch
            # Correct scale for the final incomplete accumulation group.
            group_start = (batch_idx // args.grad_accum) * args.grad_accum
            group_size = min(args.grad_accum, n_batches - group_start)
            should_sync = ((batch_idx + 1) % args.grad_accum == 0) or (batch_idx + 1 == n_batches)
            sync_ctx = ddp_model.no_sync() if world_size > 1 and not should_sync else nullcontext()
            with sync_ctx:
                with torch.autocast("cuda", dtype=dtype): loss = ddp_model(**batch)
                if not torch.isfinite(loss): raise FloatingPointError(f"Loss NaN/Inf ở epoch={epoch}, batch={batch_idx}")
                scaled_loss = loss / group_size
                scaler.scale(scaled_loss).backward()
            if should_sync:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer); scaler.update()
                did_update = not (use_scaler and scaler.get_scale() < scale_before)
                if did_update: scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if did_update: global_step += 1
                if is_main(rank) and global_step and global_step % 20 == 0:
                    print(f"epoch={epoch+1}/{args.epochs} batch={batch_idx+1}/{n_batches} step={global_step} loss={float(loss.detach()):.4f}", flush=True)
                elapsed_seconds = time.monotonic() - run_started_at
                time_limit_reached = elapsed_seconds >= runtime_limit_seconds
                if (global_step and global_step % args.save_every_steps == 0) or time_limit_reached:
                    barrier(world_size)
                    save_checkpoint(output_dir, model, optimizer, scheduler, scaler, epoch, batch_idx+1,
                        global_step, best_val, False, rank,
                        {"base_checkpoint": str(old_ckpt), "resume_source": str(args.resume_from or ""),
                         "dtype": str(dtype), "world_size": world_size, "elapsed_seconds": round(elapsed_seconds, 2),
                         "stop_reason": "runtime_limit" if time_limit_reached else "periodic"})
                    barrier(world_size)
                if time_limit_reached:
                    if is_main(rank): print(f"[TIME LIMIT] {elapsed_seconds/3600:.2f} giờ; đã lưu checkpoint, dừng an toàn.", flush=True)
                    stop_for_runtime = True
            del batch, loss, scaled_loss
            if stop_for_runtime:
                break

        if stop_for_runtime:
            break
        resume_batch = 0
        barrier(world_size)
        if is_main(rank):
            val = validation_loss(model, val_ds, collate_fn, device, dtype, args.val_images)
            improved = val < best_val
            if improved: best_val = val
            print(f"[VALIDATION] epoch={epoch+1} loss={val:.5f} best={best_val:.5f} improved={improved}", flush=True)
            save_checkpoint(output_dir, model, optimizer, scheduler, scaler, epoch+1, 0,
                global_step, best_val, improved, rank,
                {"base_checkpoint": str(old_ckpt), "best_checkpoint": "", "dtype": str(dtype), "world_size": world_size,
                 "val_loss": val, "source_run_name": run_state.get("run_name"), "source_experiment": run_state.get("experiment")})
            # Save a small machine-readable run config alongside checkpoints.
            atomic_json(output_dir / "finetune_config.json", {
                "source_bundle": str(args.checkpoint), "source_checkpoint": str(old_ckpt), "coco_root": str(coco_root),
                "epochs": args.epochs, "batch_size_per_gpu": args.batch_size, "grad_accum": args.grad_accum,
                "world_size": world_size, "effective_batch_approx": args.batch_size * world_size * args.grad_accum,
                "lr_projector": args.lr_projector, "lr_lora": args.lr_lora, "best_val_loss": best_val,
                "model_revisions": revisions, "base_model": cfg.get("llm_model_id", "Qwen/Qwen2.5-1.5B")})
        barrier(world_size)

    if is_main(rank):
        if stop_for_runtime:
            print("ĐÃ DỪNG AN TOÀN DO GIỚI HẠN THỜI GIAN. Output:", output_dir, flush=True)
        else:
            print("HOÀN TẤT fine-tune. Output:", output_dir, flush=True)
        if (output_dir / "latest.json").exists(): print("Latest checkpoint:", json.loads((output_dir / "latest.json").read_text()), flush=True)
        if (output_dir / "best.json").exists(): print("Best checkpoint:", json.loads((output_dir / "best.json").read_text()), flush=True)
    barrier(world_size)
    if dist.is_initialized(): dist.destroy_process_group()


if __name__ == "__main__":
    main()
