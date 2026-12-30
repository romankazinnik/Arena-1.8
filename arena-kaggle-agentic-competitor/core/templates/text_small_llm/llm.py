"""The model both scripts build: a frozen small language model with LoRA adapters and a classification head.

LoRA is written out here in a few lines (no extra library): each chosen linear layer W keeps its frozen
weights and gets a small trainable update, W x + (alpha / r) * B(A(x)), with A and B of rank r.
"""
import torch
from transformers import AutoModel

import tools


def four_bit(folder, dev):
    """True when the model should be loaded in 4-bit: ARENA_LOAD_4BIT=1 forces it, =0 forbids it; otherwise when
    its weights in half precision would take more than 60% of the GPU's memory."""
    import os
    from pathlib import Path
    want = os.environ.get("ARENA_LOAD_4BIT", "")
    if dev.type != "cuda" or want == "0":
        return False
    if want == "1":
        return True
    size = sum(f.stat().st_size for f in Path(folder).glob("*.safetensors")) or sum(
        f.stat().st_size for f in Path(folder).glob("*.bin"))
    half = size / 2 if size and _stored_float32(folder) else size          # bytes in bfloat16
    return half > 0.6 * torch.cuda.get_device_properties(dev).total_memory


def _stored_float32(folder):
    import json
    from pathlib import Path
    try:
        return json.loads((Path(folder) / "config.json").read_text()).get("torch_dtype", "float32") == "float32"
    except (OSError, ValueError):
        return True


def checkpointed(model):
    """Switches on gradient checkpointing (training only): slower steps, far less GPU memory for a deep model.
    ARENA_GRAD_CHECKPOINT=0 switches it off. It needs no gradient at the model's input (use_reentrant=False)."""
    import os
    if os.environ.get("ARENA_GRAD_CHECKPOINT", "1") == "0":
        return model
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        print("gradient checkpointing: on", flush=True)
    except Exception as e:                       # an architecture without it trains as before
        print(f"gradient checkpointing not available for this model: {type(e).__name__}: {e}", flush=True)
    return model


def body(folder, dev):
    """The language model without its word-prediction layer, frozen: in half precision on a GPU that supports it,
    or in 4-bit (bitsandbytes, NF4, bfloat16 arithmetic) when it would not fit otherwise."""
    if four_bit(folder, dev):
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModel.from_pretrained(folder, quantization_config=quant, device_map={"": dev.index or 0})
        model.requires_grad_(False)
        print(f"loaded {folder} in 4-bit: {torch.cuda.memory_allocated() / 2**30:.1f} GB on the GPU", flush=True)
        return checkpointed(model)
    model = AutoModel.from_pretrained(folder)
    model.requires_grad_(False)
    return model.to(device=dev, dtype=torch.bfloat16 if tools.half_precision(dev) else torch.float32)


class LoRA(torch.nn.Module):
    """A frozen linear layer plus its trainable low-rank update (kept in float32)."""

    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        self.a = torch.nn.Linear(base.in_features, r, bias=False)
        self.b = torch.nn.Linear(r, base.out_features, bias=False)
        torch.nn.init.kaiming_uniform_(self.a.weight, a=5 ** 0.5)
        torch.nn.init.zeros_(self.b.weight)                  # the update starts at zero: training starts from the base model
        self.scale, self.drop = alpha / r, torch.nn.Dropout(dropout)

    def forward(self, x):
        y = self.base(x)
        return y + (self.b(self.a(self.drop(x).to(self.a.weight.dtype))) * self.scale).to(y.dtype)


def add_adapters(model, r, alpha, dropout, dev):
    """Wraps the attention projection layers of the model. Returns the adapters as {layer name: LoRA}."""
    last = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    targets = next((set(w) for w in (("q_proj", "v_proj"), ("query", "value"), ("q_lin", "v_lin")) if set(w) <= last), None)
    if targets is None:
        raise SystemExit(f"no attention projection layers found to attach adapters to; linear layers: {sorted(last)[:20]}")
    adapters = {}
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, torch.nn.Linear):
                wrapped = LoRA(child, r, alpha, dropout).to(dev)   # moves the new A and B; the frozen layer keeps its precision
                setattr(module, child_name, wrapped)
                adapters[f"{name}.{child_name}"] = wrapped
    return adapters


def adapter_weights(adapters):
    return {f"{name}.{part}": getattr(m, part).weight.detach().cpu() for name, m in adapters.items() for part in ("a", "b")}


def load_adapter_weights(adapters, saved):
    for name, m in adapters.items():
        for part in ("a", "b"):
            getattr(m, part).weight.data.copy_(saved[f"{name}.{part}"])


def last_token(model, x, mask, amp):
    """The model's output at the last real token of every text, as float32."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        hidden = model(input_ids=x, attention_mask=mask).last_hidden_state
    return hidden[torch.arange(len(x), device=x.device), mask.sum(dim=1) - 1].float()
