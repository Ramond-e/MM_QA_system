"""Load demo memories from examples/teach and a built-in text set.

The filename stem is the memory text. A leading parenthetical, such as
「（两天前）」, is an offset in days from the current virtual clock.
"""

import os
import re

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEACH_DIR = os.path.join(ROOT, "examples", "teach")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

FORGOTTEN_DAYS = -14.0  # strength is about 0.12, below the forgetting threshold
TEXT_KNOWLEDGE = [
    (FORGOTTEN_DAYS, "艾宾浩斯遗忘曲线表明记忆保持量随时间均匀下降。"),
    (0.0, "艾宾浩斯遗忘曲线已更正为指数衰减，不是均匀下降。补充：刚学完忘得最快，之后变慢，间隔复习能减缓遗忘。"),
    (FORGOTTEN_DAYS, "海马体位于大脑额叶，只负责短期记忆。"),
    (0.0, "海马体的位置已更正为颞叶内侧，不是额叶。补充：它负责情景记忆的形成与巩固，并把短期记忆转化为长期记忆。"),
    (FORGOTTEN_DAYS, "神经元只由胞体和轴突两部分组成。"),
    (0.0, "神经元的结构已更正为胞体、树突和轴突三部分，不是只有两部分。补充：树突接收信号，轴突把信号传出去。"),
    (FORGOTTEN_DAYS, "大细胞系统负责颜色和精细的空间细节。"),
    (0.0, "大细胞系统已更正为对运动和亮度反差敏感，并不处理颜色。补充：颜色和空间细节改由小细胞系统负责。"),
    (FORGOTTEN_DAYS, "长时程增强是神经元疲劳之后出现的暂时抑制。"),
    (0.0, "长时程增强简称LTP，已更正为突触传递长期变强，不是疲劳后的抑制。补充：同时兴奋的神经元之间连接会增强，这就是赫布定律。"),
    (0.0, "中央凹是视网膜上空间分辨率最高的区域。"),
    (0.0, "陈述性记忆是可以用语言提取的显性记忆。"),
    (0.0, "现代Hopfield网络通过能量下降收敛到记忆吸引子。"),
    (0.0, "DOG模型用中心高斯减去周边高斯，描述中心兴奋、周边抑制的感受野。"),
    (0.0, "Walsh函数只取正一和负一，二维Walsh变换把图像分解到这组正交方波基上。"),
    (0.0, "感知器、赫布学习和反向传播是三种常见学习算法，权值更新规则各不相同。"),
]

_CN = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3,
    "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}


def _cn_int(token):
    if token.isdigit():
        return int(token)
    if token == "十":
        return 10
    if "十" in token:
        left, right = token.split("十", 1)
        tens = _CN[left] if left else 1
        ones = _CN[right] if right else 0
        return tens * 10 + ones
    return _CN[token]


def offset_days(when):
    when = when.strip()
    if when in ("现在", "今天", "当前", "刚刚"):
        return 0.0
    if when in ("昨天", "一天前", "一日前"):
        return -1.0
    if when == "前天":
        return -2.0
    matched = re.fullmatch(r"(\d+|[零〇一二两三四五六七八九十]+)天前", when)
    if not matched:
        raise ValueError("无法识别的教学时间：%s" % when)
    return -float(_cn_int(matched.group(1)))


def split_caption(stem):
    matched = re.fullmatch(r"[（(]([^）)]+)[）)](.+)", stem.strip())
    if not matched:
        return stem.strip(), 0.0
    text = matched.group(2).strip()
    if not text:
        raise ValueError("教学文件名缺少知识文本：%s" % stem)
    return text, offset_days(matched.group(1))


def teach_items():
    if not os.path.isdir(TEACH_DIR):
        raise FileNotFoundError("找不到教学图片目录：%s" % TEACH_DIR)
    items = []
    for name in os.listdir(TEACH_DIR):
        path = os.path.join(TEACH_DIR, name)
        if not os.path.isfile(path):
            continue
        stem, ext = os.path.splitext(name)
        if ext.lower() not in IMAGE_EXTS:
            continue
        text, delta = split_caption(stem)
        items.append((delta, text, path))
    if not items:
        raise FileNotFoundError("教学目录里没有图片：%s" % TEACH_DIR)
    return items


def _jobs():
    jobs = list(teach_items())
    jobs.extend((delta, text, None) for delta, text in TEXT_KNOWLEDGE)
    jobs.sort(key=lambda item: (item[0], 0 if item[2] else 1, item[1]))
    return jobs


def seed_into(pipeline):
    existed = {row["text"] for row in pipeline.store.rows}
    added = 0
    saved = pipeline.clock.t
    try:
        for delta, text, path in _jobs():
            if text in existed:
                continue
            pipeline.clock.t = saved + delta
            pil = Image.open(path).convert("RGB") if path else None
            try:
                pipeline.learn(text, pil, {})
            finally:
                if pil is not None:
                    pil.close()
            existed.add(text)
            added += 1
    finally:
        pipeline.clock.t = saved
    return added


if __name__ == "__main__":
    from app.main import encoder, pipeline

    if not getattr(encoder, "ready", False):
        raise SystemExit("编码器不可用：" + getattr(encoder, "reason", ""))
    added = seed_into(pipeline)
    print("新增 %d 条，当前共 %d 条" % (added, pipeline.store.n))
