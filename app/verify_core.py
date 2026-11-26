"""Mechanism checks that do not load Chinese-CLIP.

Covers persistence, forgetting, Hopfield retrieval, saliency, and citations.
"""
import math
import os
import shutil
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from app.core.citation import check
from app.core.clock import Clock
from app.core.evidence_store import load_store
from app.core.hopfield import ModernHopfield
from app.core.memory import MemoryDynamics
from app.core.pipeline import Pipeline
from app.core.saliency import SpatialSaliency
from app.core.utils import to_bgr
from PIL import Image


def check_citation():
    ok = check("根据证据，海马体负责情景记忆 [1]。")
    assert ok["cited"] == [1] and ok["invalid"] == [] and ok["missing"] is False
    bad = check("见 [2] 和 [1]。")
    assert bad["invalid"] == [2] and bad["missing"] is False
    bare = check("我不确定。")
    assert bare["missing"] is True and bare["cited"] == []


def check_memory_and_store():
    dynamics = MemoryDynamics(0.15)
    assert abs(dynamics.strength(0, 0) - 1) < 1e-9
    assert abs(dynamics.strength(0, 10) - math.exp(-1.5)) < 1e-9
    assert dynamics.strength(0, 10, t_rehearse=10) == 1.0

    folder = tempfile.mkdtemp(prefix="qa-store-")
    try:
        path = os.path.join(folder, "knowledge.json")
        store = load_store(path, 4)
        assert store.n == 0
        store.add("第一条", torch.ones(4), now=0.0)
        store.add("第二条", torch.ones(4), now=0.0)
        dynamics.rehearse(0, store, now=3.0)
        reloaded = load_store(path, 4)
        assert reloaded.n == 2
        assert reloaded.rehearse[0] == 3.0
        assert "strength" not in reloaded.rows[0]
        assert abs(dynamics.strength(reloaded.t_create[0], 3.0, reloaded.rehearse.get(0)) - 1) < 1e-9
        aged = dynamics.strength(reloaded.t_create[1], 3.0, reloaded.rehearse.get(1))
        assert aged < 0.7
        torch.save(reloaded.text_vectors, os.path.join(folder, "vectors.pt"))
        legacy = load_store(path, 4)
        assert legacy.n == 2 and legacy.has_image == [False, False]
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def check_hopfield():
    torch.manual_seed(0)
    patterns = F.normalize(torch.randn(5, 32), dim=1)
    query = F.normalize(patterns[2] + 0.05 * torch.randn(32), dim=0)
    out = ModernHopfield(beta=20.0, iters=8).retrieve(query, patterns)
    assert int(out["activation"].argmax()) == 2
    assert len(out["energy_curve"]) == 8
    assert math.isfinite(out["energy_curve"][-1])


def check_saliency():
    canvas = np.zeros((180, 220, 3), dtype=np.uint8)
    canvas[40:110, 130:190] = (240, 240, 240)
    saliency, boxes = SpatialSaliency().bottom_up(to_bgr(Image.fromarray(canvas)))
    assert saliency.shape == (180, 220)
    assert boxes

    def overlap(box):
        x, y, w, h = box
        ix1, iy1 = max(x, 130), max(y, 40)
        ix2, iy2 = min(x + w, 190), min(y + h, 110)
        return max(0, ix2 - ix1) * max(0, iy2 - iy1) > 0

    assert any(overlap(box) for box in boxes)

    color = np.zeros((180, 220, 3), dtype=np.uint8)
    color[:, :] = (20, 150, 20)
    color[50:120, 40:110] = (252, 30, 30)
    color_map, color_boxes = SpatialSaliency().bottom_up(to_bgr(Image.fromarray(color)))
    assert color_map[80:90, 70:80].mean() > color_map[10:30, 10:30].mean() * 2

    def cover_red(box):
        x, y, w, h = box
        ix1, iy1 = max(x, 40), max(y, 50)
        ix2, iy2 = min(x + w, 110), min(y + h, 120)
        return max(0, ix2 - ix1) * max(0, iy2 - iy1) > 0

    assert any(cover_red(box) for box in color_boxes)

    page = [10, 10, 800, 600]
    upper = [500, 80, 200, 120]
    middle = [520, 210, 160, 40]
    lower = [510, 260, 180, 200]
    grouped = SpatialSaliency()._group_objects([page, upper, middle, lower], (700, 900))
    assert len(grouped) == 2
    photo = min(grouped, key=lambda box: box[2] * box[3])
    assert photo[0] <= 500 and photo[1] <= 80
    assert photo[0] + photo[2] >= 690 and photo[1] + photo[3] >= 460

    body = [40, 30, 400, 180]
    below = [80, 250, 220, 80]
    joined = SpatialSaliency()._group_objects([body, below], (400, 500))
    assert len(joined) == 1
    assert joined[0][1] <= 30 and joined[0][1] + joined[0][3] >= 330
    far = [80, 360, 220, 40]
    apart = SpatialSaliency()._group_objects([body, far], (400, 500))
    assert len(apart) == 2


class _Cfg:
    forget_thr = 0.2
    answer_low = 0.15
    answer_high = 0.30


class _ToyEncoder:
    def __init__(self):
        self.cache = {}

    def text(self, text):
        if "线粒体" in text:
            key = 1
        elif "海马" in text:
            key = 2
        else:
            key = 3
        if key not in self.cache:
            gen = torch.Generator().manual_seed(key)
            self.cache[key] = F.normalize(torch.randn(16, generator=gen), dim=0)
        return self.cache[key]

    def image(self, _pil):
        return self.text("image")


class _ToyGenerator:
    def stream(self, _question, evidence, tier="high"):
        assert tier in ("high", "mid")
        yield "依据已检索证据：%s [1]。" % evidence["text"]

    def stream_open(self, _question):
        yield "知识库没有这条，下面按模型自己的知识回答。"


def check_pipeline():
    folder = tempfile.mkdtemp(prefix="qa-pipe-")
    try:
        store = load_store(os.path.join(folder, "knowledge.json"), 16)
        clock = Clock()
        pipe = Pipeline(
            _Cfg(), None, store, _ToyEncoder(), SpatialSaliency(),
            ModernHopfield(beta=8, iters=4), MemoryDynamics(0.15),
            _ToyGenerator(), clock,
        )
        empty = pipe.handle("线粒体做什么", force="query")
        assert empty.get("empty") and "空" in empty["hint"]

        learned = pipe.handle("线粒体负责有氧呼吸。", force="teach")
        assert learned["action"] == "learned" and learned["n"] == 1
        hit = pipe.handle("线粒体做什么", force="query")
        assert hit["chosen"]["text"].startswith("线粒体负责")
        assert hit["viz"]["channel"] == "text"
        assert hit["viz"]["tier"] == "high"
        assert "[1]" in "".join(hit["stream"])
        assert store.rows[0].get("t_rehearse") == 0.0
        assert store.has_image[0] is False

        clock.advance(30)
        forgotten = pipe.handle("线粒体做什么", force="query")
        assert forgotten.get("empty") and "遗忘" in forgotten["hint"]

        pipe.handle("线粒体只负责产生热量。", force="teach")
        updated = pipe.handle("线粒体做什么", force="query")
        assert updated["chosen"]["text"].startswith("线粒体只负责")
        assert "strength" not in store.rows[0]

        picture = Image.new("RGB", (64, 64), (220, 40, 40))
        taught = pipe.handle("这张图里的水果是苹果。", picture, force="teach")
        assert taught["action"] == "learned"
        assert store.has_image[-1] is True
        seen = pipe.handle("图里红色的是什么", picture, force="query")
        assert seen["viz"]["channel"] == "image"
        assert "苹果" in seen["chosen"]["text"]
    finally:
        shutil.rmtree(folder, ignore_errors=True)


class _ScriptEncoder:
    def text(self, text):
        table = {
            "说明": [1.0, 0.0, 0.0],
            "接近": [0.22, 0.976, 0.0],
            "无关": [0.0, 1.0, 0.0],
            "图里是什么": [1.0, 0.0, 0.0],
        }
        return F.normalize(torch.tensor(table.get(text, [1.0, 0.0, 0.0])), dim=0)

    def image(self, pil):
        red = pil.getpixel((0, 0))[0] > 128
        vec = [0.0, 1.0, 0.0] if red else [0.0, 0.0, 1.0]
        return F.normalize(torch.tensor(vec), dim=0)


class _FlagGen:
    def __init__(self):
        self.calls = []

    def stream(self, _question, evidence, tier="high"):
        self.calls.append(tier)
        yield evidence["text"] + " [1]"

    def stream_open(self, _question):
        self.calls.append("open")
        yield "模型自己的回答"


def check_tiers():
    folder = tempfile.mkdtemp(prefix="qa-tier-")
    try:
        store = load_store(os.path.join(folder, "knowledge.json"), 3)
        clock = Clock()
        gen = _FlagGen()
        pipe = Pipeline(
            _Cfg(), None, store, _ScriptEncoder(), SpatialSaliency(),
            ModernHopfield(beta=8, iters=4), MemoryDynamics(0.15), gen, clock,
        )
        blue = Image.new("RGB", (64, 64), (20, 20, 220))
        pipe.handle("说明", blue, force="teach")
        red = Image.new("RGB", (64, 64), (220, 20, 20))
        fallback = pipe.handle("图里是什么", red, force="query")
        assert fallback["viz"]["channel"] == "text"
        assert "说明" in fallback["chosen"]["text"]
        assert "说明" in "".join(fallback["stream"])
        assert gen.calls == ["high"]

        mid = pipe.handle("接近", force="query")
        assert mid["viz"]["tier"] == "mid"
        assert "".join(mid["stream"])
        assert gen.calls[-1] == "mid"

        low = pipe.handle("无关", force="query")
        assert low.get("open")
        assert "[1]" not in "".join(low["stream"])
        assert gen.calls == ["high", "mid", "open"]
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def check_duplicate_image_still_answers():
    folder = tempfile.mkdtemp(prefix="qa-dup-img-")
    try:
        store = load_store(os.path.join(folder, "knowledge.json"), 3)
        clock = Clock()
        gen = _FlagGen()
        pipe = Pipeline(
            _Cfg(), None, store, _ScriptEncoder(), SpatialSaliency(),
            ModernHopfield(beta=8, iters=4), MemoryDynamics(0.15), gen, clock,
        )
        red = Image.new("RGB", (64, 64), (220, 20, 20))
        pipe.handle("这是兔子", red, force="teach")
        pipe.handle("这是越南火车", red, force="teach")
        blue = Image.new("RGB", (64, 64), (20, 20, 220))
        pipe.handle("这是复古火车", blue, force="teach")
        got = pipe.handle("图里是什么", red, force="query")
        assert not got.get("open")
        assert got["viz"]["channel"] == "image"
        assert got["viz"]["tier"] == "high"
        assert "兔子" in got["chosen"]["text"] or "越南" in got["chosen"]["text"]
        assert "兔子" in "".join(got["stream"]) or "越南" in "".join(got["stream"])
        assert gen.calls[-1] == "high"
    finally:
        shutil.rmtree(folder, ignore_errors=True)


class _SameVec:
    def text(self, _text):
        return F.normalize(torch.ones(16), dim=0)

    def image(self, _pil):
        return self.text("")


def check_cone_and_clear():
    folder = tempfile.mkdtemp(prefix="qa-cone-")
    try:
        store = load_store(os.path.join(folder, "knowledge.json"), 16)
        clock = Clock()
        pipe = Pipeline(
            _Cfg(), None, store, _SameVec(), SpatialSaliency(),
            ModernHopfield(beta=8, iters=6), MemoryDynamics(0.15),
            _ToyGenerator(), clock,
        )
        pipe.handle("海马体位于颞叶内侧。", force="teach")
        pipe.handle("我是邓瑞萌", force="teach")
        pipe.handle("神经元由胞体、树突和轴突组成。", force="teach")
        who = pipe.handle("我是谁", force="query")
        assert "邓瑞萌" in who["chosen"]["text"]
        energy = who["viz"]["energy"]
        assert len(energy) == 6 and energy[0] > energy[-1] + 1e-3
        where = pipe.handle("海马体在哪里", force="query")
        assert where["chosen"]["text"].startswith("海马体")
        clock.advance(12)
        store.clear()
        clock.reset()
        assert store.n == 0 and clock.now == 0.0
        assert load_store(os.path.join(folder, "knowledge.json"), 16).n == 0
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def check_update_wins():
    folder = tempfile.mkdtemp(prefix="qa-update-")
    try:
        store = load_store(os.path.join(folder, "knowledge.json"), 16)
        clock = Clock()
        pipe = Pipeline(
            _Cfg(), None, store, _SameVec(), SpatialSaliency(),
            ModernHopfield(beta=8, iters=6), MemoryDynamics(0.15),
            _ToyGenerator(), clock,
        )
        pipe.handle("这是笔袋，我把它放在桌子上了", force="teach")
        pipe.handle("这是耳机，我放在桌子上了", force="teach")
        clock.advance(2)
        pipe.handle("这是耳机，我又放在了电脑上", force="teach")
        got = pipe.handle("我的耳机现在在哪里", force="query")
        assert "电脑" in got["chosen"]["text"]
        assert got["viz"]["channel"] == "text"
        assert got["viz"]["tier"] == "high"
        energy = got["viz"]["energy"]
        assert len(energy) == 6 and energy[0] > energy[-1] + 1e-3
        bag = pipe.handle("笔袋在哪里", force="query")
        assert bag["chosen"]["text"].startswith("这是笔袋")
        placed = pipe.handle("桌子上的耳机呢", force="query")
        assert "桌子" in placed["chosen"]["text"]
        assert "电脑" not in placed["chosen"]["text"]
    finally:
        shutil.rmtree(folder, ignore_errors=True)


class _TiedImage:
    def text(self, text):
        if "铁轨" in text:
            raw = [1.0, 0.0, 0.0]
        elif "奖状" in text:
            raw = [0.0, 1.0, 0.0]
        else:
            raw = [0.0, 0.0, 1.0]
        return F.normalize(torch.tensor(raw), dim=0)

    def image(self, _pil):
        return F.normalize(torch.tensor([1.0, 0.0, 0.0]), dim=0)


def check_image_defers_to_words():
    folder = tempfile.mkdtemp(prefix="qa-bind-")
    try:
        store = load_store(os.path.join(folder, "knowledge.json"), 3)
        pipe = Pipeline(
            _Cfg(), None, store, _TiedImage(), SpatialSaliency(),
            ModernHopfield(beta=8, iters=4), MemoryDynamics(0.15),
            _ToyGenerator(), Clock(),
        )
        picture = Image.new("RGB", (32, 32), (220, 30, 30))
        pipe.handle("这是铁轨", picture, force="teach")
        pipe.handle("这是美赛奖状", picture, force="teach")
        got = pipe.handle("铁轨在哪里", picture, force="query")
        assert "铁轨" in got["chosen"]["text"]
        assert got["viz"]["channel"] == "text"
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def check_generic_question_refuses():
    folder = tempfile.mkdtemp(prefix="qa-what-")
    try:
        store = load_store(os.path.join(folder, "knowledge.json"), 16)
        pipe = Pipeline(
            _Cfg(), None, store, _SameVec(), SpatialSaliency(),
            ModernHopfield(beta=8, iters=4), MemoryDynamics(0.15),
            _ToyGenerator(), Clock(),
        )
        for sentence in ("这是铁轨", "这是苹果", "这是我的耳机"):
            pipe.handle(sentence, force="teach")
        got = pipe.handle("这是什么", force="query")
        assert got.get("open")
        assert "[1]" not in "".join(got["stream"])

        picture = Image.new("RGB", (32, 32), (180, 180, 190))
        store2 = load_store(os.path.join(folder, "img.json"), 16)
        pipe2 = Pipeline(
            _Cfg(), None, store2, _SameVec(), SpatialSaliency(),
            ModernHopfield(beta=8, iters=4), MemoryDynamics(0.15),
            _ToyGenerator(), Clock(),
        )
        for sentence in ("这是铁轨", "这是苹果", "这是我的耳机"):
            pipe2.handle(sentence, picture, force="teach")
        seen = pipe2.handle("这是什么", picture, force="query")
        assert seen.get("open")
        assert "[1]" not in "".join(seen["stream"])
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def check_fragment_asks_the_model():
    folder = tempfile.mkdtemp(prefix="qa-laptop-")
    try:
        store = load_store(os.path.join(folder, "knowledge.json"), 16)
        pipe = Pipeline(
            _Cfg(), None, store, _SameVec(), SpatialSaliency(),
            ModernHopfield(beta=8, iters=4), MemoryDynamics(0.15),
            _ToyGenerator(), Clock(),
        )
        for sentence in ("这是铁轨，火车的轨道", "这是苹果，红色可食用的", "我的班级是计算机5班"):
            pipe.handle(sentence, force="teach")
        got = pipe.handle("你知道笔记本电脑吗", force="query")
        assert got.get("open")
        assert "铁轨" not in "".join(got["stream"])
        assert "[1]" not in "".join(got["stream"])
    finally:
        shutil.rmtree(folder, ignore_errors=True)


class _SizeEncoder:
    def __init__(self):
        self.sizes = []

    def text(self, _text):
        return F.normalize(torch.ones(16), dim=0)

    def image(self, pil):
        self.sizes.append(pil.size)
        return self.text("")


def check_teach_stores_whole_image():
    folder = tempfile.mkdtemp(prefix="qa-whole-")
    try:
        store = load_store(os.path.join(folder, "knowledge.json"), 16)
        enc = _SizeEncoder()
        pipe = Pipeline(
            _Cfg(), None, store, enc, SpatialSaliency(),
            ModernHopfield(beta=8, iters=4), MemoryDynamics(0.15),
            _ToyGenerator(), Clock(),
        )
        picture = Image.new("RGB", (80, 60), (12, 40, 90))
        taught = pipe.handle("这是一整张图", picture, force="teach")
        assert taught["vis"].get("whole") is True
        assert "focus" not in taught["vis"]
        assert enc.sizes == [(80, 60)]

        seen = {}
        real = pipe.saliency.bottom_up
        def _mark(bgr):
            seen["rail"] = True
            return real(bgr)
        pipe.saliency.bottom_up = _mark
        rail = pipe.handle("这是铁轨", picture, force="teach")
        assert seen.get("rail") is True
        assert rail["vis"].get("whole") is not True
        assert "focus" in rail["vis"] and "cand" in rail["vis"]
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main():
    check_citation()
    check_memory_and_store()
    check_hopfield()
    check_saliency()
    check_pipeline()
    check_tiers()
    check_duplicate_image_still_answers()
    check_cone_and_clear()
    check_update_wins()
    check_image_defers_to_words()
    check_generic_question_refuses()
    check_fragment_asks_the_model()
    check_teach_stores_whole_image()
    print("核心机制检查通过：引用、遗忘落盘、Hopfield 召回、显著性候选、教学-遗忘-更正")


if __name__ == "__main__":
    main()
