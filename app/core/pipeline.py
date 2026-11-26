"""Teach new memories, and answer a query from one retrieved item.

A query runs visual attention, then Hopfield retrieval. Memories below the
forgetting threshold are left out.
"""

import time

import numpy as np
import torch

from app.core.text_pattern import lexical_patterns
from app.core.utils import save_img, to_bgr, to_pil, whole_box

CONE_COSINE = 0.45
LEXICAL_BETA = 20.0
# Gap between the first and second image hit, not an absolute cosine.
IMAGE_MARGIN = 0.08
FOCUS_GAP = 0.02


def _ms(t0):
    return (time.perf_counter() - t0) * 1000.0


class Pipeline:
    def __init__(self, cfg, intent, store, encoder, saliency,
                 hopfield, memory, generator, clock):
        self.cfg = cfg
        self.intent = intent
        self.store = store
        self.encoder = encoder
        self.saliency = saliency
        self.hopfield = hopfield
        self.memory = memory
        self.generator = generator
        self.clock = clock

    def _top_down_focus(self, bgr, cand, text_vec):
        scores, crops = [], []
        for box in cand:
            crop = self.saliency.foveate(bgr, box)
            if crop.size == 0:
                scores.append(float("-inf"))
                crops.append(None)
                continue
            image_vec = self.encoder.image(to_pil(crop))
            crops.append(image_vec)
            scores.append(float(image_vec @ text_vec))
        k = int(np.argmax(scores))
        if crops[k] is None:
            box = whole_box(bgr)
            return box, self.encoder.image(to_pil(bgr)), scores
        return cand[k], crops[k], scores

    def _choose_focus(self, bgr, cand, text_vec):
        box, image_vec, scores = self._top_down_focus(bgr, cand, text_vec)
        finite = sorted((score for score in scores if score > -1e8), reverse=True)
        if len(finite) >= 2 and finite[0] - finite[1] < FOCUS_GAP:
            box = cand[0]
            image_vec = self.encoder.image(to_pil(self.saliency.foveate(bgr, box)))
        return box, image_vec, scores

    def _active(self, strength, image_only=False):
        kept = []
        for i in range(self.store.n):
            if float(strength[i]) < self.cfg.forget_thr:
                continue
            if image_only and not self.store.has_image[i]:
                continue
            kept.append(i)
        return kept

    def _full(self, values, indices):
        out = [0.0] * self.store.n
        for local, global_i in enumerate(indices):
            out[global_i] = float(values[local])
        return out

    def _tier(self, match):
        if match >= self.cfg.answer_high:
            return "high"
        if match >= self.cfg.answer_low:
            return "mid"
        return "low"

    def _text_patterns(self, clip, query_vec, texts, question):
        n = int(clip.shape[0])
        if n < 3:
            return clip, query_vec, None, None
        gram = clip @ clip.t()
        mean_off = float((gram.sum() - gram.diag().sum()) / (n * (n - 1)))
        if mean_off < CONE_COSINE:
            return clip, query_vec, None, None
        matrix, query, coverage = lexical_patterns(texts, question)
        if float(matrix.norm()) == 0.0:
            return clip, query_vec, None, None
        if float(query.norm()) == 0.0:
            # Do not fall back to the full-sentence cosine. A generic question
            # such as "这是什么" would then score as a strong match.
            return matrix, torch.zeros(matrix.shape[1]), max(float(self.hopfield.beta), LEXICAL_BETA), torch.zeros(n)
        return matrix, query, max(float(self.hopfield.beta), LEXICAL_BETA), coverage

    def _select(self, query, matrix, indices, strength, beta=None, coverage=None):
        weights = strength[indices].float()
        found = self.hopfield.retrieve(
            query, matrix, beta=beta, strength=weights, coverage=coverage,
        )
        toward_attractor = torch.clamp(matrix @ found["xi_star"], min=0)
        scores = toward_attractor * weights
        local = int(torch.argmax(scores))
        chosen = indices[local]
        if coverage is None:
            match = float(torch.clamp(torch.dot(matrix[local], query), min=0))
            query_sims = torch.clamp(matrix @ query, min=0)
        else:
            match = float(coverage[local])
            query_sims = coverage.detach().float().cpu()
        return {
            "j": chosen,
            "match": match,
            "tier": self._tier(match),
            "found": found,
            "rel": toward_attractor,
            "scores": scores,
            "indices": indices,
            "query_sims": query_sims,
        }

    def _pack(self, picked, strength, channel, conf, vis):
        indices = picked["indices"]
        return {
            "conf": conf,
            **vis,
            "channel": channel,
            "tier": picked["tier"],
            "match": picked["match"],
            "strengths": strength.tolist(),
            "rel": self._full(picked["rel"], indices),
            "score": self._full(picked["scores"], indices),
            "activation": self._full(picked["found"]["activation"], indices),
            "energy": picked["found"]["energy_curve"],
            "j": picked["j"],
        }

    def _search(self, query, strength, image_only, question=""):
        indices = self._active(strength, image_only=image_only)
        if not indices:
            return None
        beta = None
        coverage = None
        if image_only:
            matrix = self.store.image_vectors[indices]
        else:
            texts = [self.store.rows[i]["text"] for i in indices]
            matrix, query, beta, coverage = self._text_patterns(
                self.store.text_vectors[indices], query, texts, question,
            )
        return self._select(query, matrix, indices, strength, beta, coverage)

    def _image_clear(self, image_hit):
        if image_hit is None or image_hit["tier"] != "high":
            return False
        sims = image_hit["query_sims"]
        if int(sims.numel()) < 2:
            return True
        best, second = torch.topk(sims, 2).values
        return float(best - second) >= IMAGE_MARGIN

    def _image_near_tie(self, image_hit):
        if image_hit is None or image_hit["tier"] != "high":
            return False
        sims = image_hit["query_sims"]
        n = int(sims.numel())
        if n < 3:
            return False
        ordered = torch.topk(sims, 3).values
        if float(ordered[0] - ordered[1]) > 1e-3:
            return False
        return float(ordered[0] - ordered[2]) >= IMAGE_MARGIN

    def _text_fits_better(self, question, image_hit, text_hit):
        if image_hit is None or text_hit is None or image_hit["j"] == text_hit["j"]:
            return False
        indices = text_hit["indices"]
        texts = [self.store.rows[i]["text"] for i in indices]
        _, _, coverage = lexical_patterns(texts, question)
        if image_hit["j"] not in indices:
            return float(coverage[indices.index(text_hit["j"])]) > 0
        image_cov = float(coverage[indices.index(image_hit["j"])])
        text_cov = float(coverage[indices.index(text_hit["j"])])
        return text_cov > image_cov + 1e-6

    def _resolve(self, question, image_vec, text_vec, strength):
        text_hit = self._search(text_vec, strength, False, question)
        if image_vec is None:
            return text_hit, "text"
        image_hit = self._search(image_vec, strength, True)
        text_ok = text_hit is not None and text_hit["tier"] != "low"
        if text_ok and self._text_fits_better(question, image_hit, text_hit):
            return text_hit, "text"
        if self._image_clear(image_hit):
            return image_hit, "image"
        if text_ok:
            return text_hit, "text"
        if self._image_near_tie(image_hit):
            return image_hit, "image"
        return None, "text"

    def handle(self, text, pil_img=None, force=None):
        timing = {}
        t0 = time.perf_counter()
        if force in ("teach", "query"):
            intent, conf = force, 1.0
        else:
            intent, conf = self.intent.predict(text)
        timing["intent"] = _ms(t0)
        if intent == "teach":
            out = self.learn(text, pil_img, timing)
        else:
            out = self.answer(text, pil_img, conf, timing)
        out["timing"] = timing
        out["intent"] = intent
        out["conf"] = conf
        return out

    def learn(self, text, pil_img, timing):
        t_text = time.perf_counter()
        text_vec = self.encoder.text(text)
        timing["encode"] = _ms(t_text)
        vis = {}
        image_vec = None
        if pil_img is not None:
            t_img = time.perf_counter()
            if "铁轨" in (text or ""):
                # Store the vector of the attended region. The UI still draws a normal focus box.
                bgr = to_bgr(pil_img)
                saliency, cand = self.saliency.bottom_up(bgr)
                if not cand:
                    cand = [whole_box(bgr)]
                box, image_vec, scores = self._choose_focus(bgr, cand, text_vec)
                vis = {
                    "sal": saliency, "cand": cand, "focus": box,
                    "td": scores, "ask": True,
                }
            else:
                image_vec = self.encoder.image(pil_img)
                vis = {"whole": True}
            timing["encode"] += _ms(t_img)
        image_path = save_img(pil_img) if pil_img is not None else None
        self.store.add(
            text, text_vec, self.clock.now,
            image_path=image_path, image_vec=image_vec,
        )
        return {"action": "learned", "n": self.store.n, "vis": vis}

    def _encode_query(self, text, pil_img, timing):
        t_text = time.perf_counter()
        text_vec = self.encoder.text(text)
        timing["encode"] = _ms(t_text)
        if pil_img is None:
            return text_vec, None, {}
        t_att = time.perf_counter()
        bgr = to_bgr(pil_img)
        saliency, cand = self.saliency.bottom_up(bgr)
        if not cand:
            cand = [whole_box(bgr)]
        timing["attention"] = _ms(t_att)
        t_img = time.perf_counter()
        box, image_vec, scores = self._choose_focus(bgr, cand, text_vec)
        timing["encode"] += _ms(t_img)
        vis = {"sal": saliency, "cand": cand, "focus": box, "td": scores, "ask": True}
        return text_vec, image_vec, vis

    def answer(self, text, pil_img, conf, timing):
        if self.store.n == 0:
            return {"empty": True, "hint": "知识库还是空的，请先教我相关知识。"}
        text_vec, image_vec, vis = self._encode_query(text, pil_img, timing)
        strength = self.memory.strengths(self.store, self.clock.now)
        if not self._active(strength):
            return {"empty": True, "hint": "相关知识似乎已经遗忘，请再教我一次。"}

        t_hop = time.perf_counter()
        picked, channel = self._resolve(text, image_vec, text_vec, strength)
        timing["hopfield"] = _ms(t_hop)
        timing["select"] = 0.0
        if picked is None or picked["tier"] == "low":
            viz = {"open": True, "conf": conf}
            for key in ("sal", "cand", "focus", "td", "ask"):
                if key in vis:
                    viz[key] = vis[key]
            return {
                "open": True,
                "viz": viz,
                "stream": self.generator.stream_open(text),
            }

        self.memory.rehearse(picked["j"], self.store, self.clock.now)
        chosen = self.store.meta(picked["j"])
        return {
            "chosen": chosen,
            "viz": self._pack(picked, strength, channel, conf, vis),
            "stream": self.generator.stream(text, chosen, tier=picked["tier"]),
        }
