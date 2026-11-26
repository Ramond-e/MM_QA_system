"""One memory binds a text vector and an optional image vector.

Strength is not written to disk.
"""

import os
import json
import torch


class EvidenceStore:
    def __init__(self, json_path, text_vectors, image_vectors, has_image, rows=None):
        self.path = json_path
        if rows is None:
            if os.path.exists(json_path):
                with open(json_path, encoding="utf-8") as fh:
                    rows = json.load(fh)
            else:
                rows = []
        self.rows = rows
        self.text_vectors = text_vectors.float().cpu()
        self.image_vectors = image_vectors.float().cpu()
        self.has_image = [bool(x) for x in has_image]
        self.n = int(self.text_vectors.shape[0])
        self.t_create = [float(r["t_create"]) for r in self.rows]
        self.rehearse = {}
        for i, row in enumerate(self.rows):
            if row.get("t_rehearse") is not None:
                self.rehearse[i] = float(row["t_rehearse"])

    @classmethod
    def empty(cls, json_path, dim):
        return cls(json_path, torch.zeros(0, dim), torch.zeros(0, dim), [], rows=[])

    def add(self, text, text_vec, now, image_path=None, image_vec=None):
        text_vec = text_vec.detach().float().cpu().view(-1)
        dim = int(self.text_vectors.shape[1])
        if text_vec.shape[0] != dim:
            raise RuntimeError("新记忆向量维数与知识库不一致")
        has_image = image_vec is not None
        if has_image:
            image_vec = image_vec.detach().float().cpu().view(-1)
            if image_vec.shape[0] != dim:
                raise RuntimeError("图片向量维数与知识库不一致")
        else:
            image_vec = torch.zeros(dim)
        self.rows.append({
            "id": self.n,
            "text": text,
            "image_path": image_path,
            "has_image": has_image,
            "source": "用户教学",
            "t_create": float(now),
        })
        self.text_vectors = torch.cat([self.text_vectors, text_vec[None]], 0)
        self.image_vectors = torch.cat([self.image_vectors, image_vec[None]], 0)
        self.has_image.append(has_image)
        self.t_create.append(float(now))
        self.n += 1
        self._persist_rows()
        self._persist_vectors()

    def clear(self):
        dim = int(self.text_vectors.shape[1]) if self.text_vectors.ndim == 2 and self.text_vectors.shape[1] else 0
        self.rows = []
        self.text_vectors = torch.zeros(0, dim)
        self.image_vectors = torch.zeros(0, dim)
        self.has_image = []
        self.t_create = []
        self.rehearse = {}
        self.n = 0
        self._persist_rows()
        self._persist_vectors()

    def mark_rehearse(self, idx, now):
        self.rehearse[idx] = float(now)
        self.rows[idx]["t_rehearse"] = float(now)
        self._persist_rows()

    def meta(self, i):
        return self.rows[i]

    def _vec_path(self):
        return os.path.join(os.path.dirname(self.path), "vectors.pt")

    def _persist_rows(self):
        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.rows, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    def _persist_vectors(self):
        torch.save({
            "text": self.text_vectors,
            "image": self.image_vectors,
            "has_image": torch.tensor(self.has_image, dtype=torch.bool),
        }, self._vec_path())


def _load_payload(vec_path):
    try:
        return torch.load(vec_path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(vec_path, map_location="cpu")


def load_store(json_path, dim):
    vec_path = os.path.join(os.path.dirname(json_path) or ".", "vectors.pt")
    rows = []
    if os.path.exists(json_path):
        with open(json_path, encoding="utf-8") as fh:
            rows = json.load(fh)
    text = image = has = None
    if os.path.exists(vec_path):
        payload = _load_payload(vec_path)
        if torch.is_tensor(payload):
            text = payload.float().cpu()
            image = torch.zeros_like(text)
            has = [False] * int(text.shape[0])
        elif isinstance(payload, dict) and torch.is_tensor(payload.get("text")):
            text = payload["text"].float().cpu()
            image = payload.get("image")
            image = image.float().cpu() if torch.is_tensor(image) else torch.zeros_like(text)
            raw = payload.get("has_image")
            if torch.is_tensor(raw):
                has = [bool(x) for x in raw.tolist()]
            else:
                has = [bool(x) for x in (raw or [])]
    if text is None or text.ndim != 2:
        text = torch.zeros(0, dim)
        image = torch.zeros(0, dim)
        has = []
    if image.ndim != 2 or image.shape[0] != text.shape[0] or image.shape[1] != text.shape[1]:
        image = torch.zeros_like(text)
    n = min(len(rows), int(text.shape[0]), len(has) if has else int(text.shape[0]))
    if not has:
        has = [False] * n
    rows = rows[:n]
    text = text[:n]
    image = image[:n]
    has = has[:n]
    if n == 0:
        text = torch.zeros(0, dim)
        image = torch.zeros(0, dim)
        has = []
    return EvidenceStore(json_path, text, image, has, rows=rows)
