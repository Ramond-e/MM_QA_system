"""Chinese-CLIP text and image embeddings."""

import os
from pathlib import Path


def _local_weights(model_name):
    """Return a local snapshot that already contains a full pytorch_model.bin."""
    folder = "models--" + model_name.replace("/", "--")
    root = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    snapshots = root / folder / "snapshots"
    if not snapshots.is_dir():
        return None
    for path in snapshots.glob("*/pytorch_model.bin"):
        if path.is_file() and path.stat().st_size > 700_000_000:
            return path.parent
    return None


class UnavailableEncoder:
    ready = False

    def __init__(self, reason):
        self.reason = reason

    def text(self, _text):
        raise RuntimeError("图文编码器不可用：" + self.reason)

    def image(self, _pil):
        raise RuntimeError("图文编码器不可用：" + self.reason)


class Encoder:
    ready = True
    reason = ""

    def __init__(self, model_name, device):
        import torch
        import torch.nn.functional as F
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor

        self._torch = torch
        self._F = F
        self.device = device
        local = _local_weights(model_name)
        source = str(local) if local is not None else model_name
        local_only = local is not None
        self.model = ChineseCLIPModel.from_pretrained(
            source, use_safetensors=False, local_files_only=local_only,
        ).to(device).eval()
        try:
            self.processor = ChineseCLIPProcessor.from_pretrained(
                source, local_files_only=local_only,
            )
        except Exception:
            if not local_only:
                raise
            self.processor = ChineseCLIPProcessor.from_pretrained(model_name)

    def _vector(self, output):
        torch = self._torch
        if torch.is_tensor(output):
            return output
        for attr in ("pooler_output", "text_embeds", "image_embeds"):
            value = getattr(output, attr, None)
            if torch.is_tensor(value):
                return value
        if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
            return output[0]
        raise TypeError("无法从编码器输出中取出向量：%s" % type(output).__name__)

    def _embed(self, batch):
        batch = {key: value.to(self.device) for key, value in batch.items()}
        return batch

    def text(self, text):
        F = self._F
        with self._torch.no_grad():
            batch = self.processor(text=[text], return_tensors="pt", padding=True)
            output = self.model.get_text_features(**self._embed(batch))
            vector = self._vector(output)
        return F.normalize(vector.float(), dim=-1)[0].detach().cpu()

    def image(self, pil):
        F = self._F
        with self._torch.no_grad():
            batch = self.processor(images=pil, return_tensors="pt")
            output = self.model.get_image_features(**self._embed(batch))
            vector = self._vector(output)
        return F.normalize(vector.float(), dim=-1)[0].detach().cpu()


def load_encoder(model_name, device):
    try:
        return Encoder(model_name, device)
    except Exception as exc:
        return UnavailableEncoder("%s: %s" % (type(exc).__name__, exc))
