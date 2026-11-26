"""Rosenblatt perceptron that separates teaching from questions.

Features are a closed set of linguistic cues, so unseen content words do not
change the vector. A positive net input is a question.
"""

import re

import numpy as np

FEATURES = (
    ("qmark", "含问号"),
    ("end_qmark", "以问号结尾"),
    ("wh_what", "疑问词“什么”"),
    ("wh_how", "疑问词“怎么/如何”"),
    ("wh_why", "疑问词“为什么”"),
    ("wh_which", "疑问词“哪/谁”"),
    ("wh_qty", "疑问词“几/多少”"),
    ("yesno_ma", "是非问“吗”"),
    ("end_ne", "句末“呢”"),
    ("a_not_a", "正反问 A不A"),
    ("modal_q", "能愿疑问"),
    ("choice_q", "选择问“还是”"),
    ("request_info", "索取信息"),
    ("remember", "记忆指令"),
    ("remember_lead", "句首记忆指令"),
    ("inform_you", "告知对方"),
    ("declarative_end", "陈述句末"),
    ("define_pattern", "定义谓词"),
    ("len_norm", "句长"),
    ("empty", "空输入"),
)

FEATURE_NAMES = [name for name, _ in FEATURES]
FEATURE_ZH = dict(FEATURES)

_RE_A_NOT_A = re.compile(r"([一-龥])不\1")
_RE_MODAL = re.compile(
    r"(是不是|有没有|能不能|会不会|要不要|对不对|好不好|行不行|可不可以|能否|是否)"
)
_RE_MODAL_MA = re.compile(r"(能|可以|会|要|行|敢).{0,8}(吗|呢)")
_REMEMBER = (
    "不要忘记", "别忘了", "帮我记住", "请记住", "记下来",
    "记一下", "记住", "记下", "帮我记", "提醒我",
)
_INFORM = ("我告诉你", "我跟你说", "告诉你", "跟你说", "你听好")
_REQUEST = (
    "想知道", "想了解", "想确认", "想问问", "请问", "告诉我", "问一下",
    "帮我查", "查一下", "查一查", "解释一下", "请解释", "分析一下",
    "帮我分析", "分析下", "帮我看", "帮我看看",
)
_DEFINE = ("位于", "称为", "叫做", "负责", "包括", "组成", "表明", "简称", "是一种")


def _has(text, words):
    return any(word in text for word in words)


def _wh_how(text):
    if _has(text, ("怎么", "怎样", "咋样", "咋")):
        return True
    return "如何" in text.replace("无论如何", "")


def _wh_which(text):
    text = text.replace("哪怕", "")
    return _has(text, ("哪里", "哪儿", "哪些", "哪个", "哪位", "谁", "何时", "什么时候", "哪"))


def _wh_qty(text):
    if _has(text, ("多少", "多久", "多大", "多长", "多远", "多高", "几点")):
        return True
    text = text.replace("几乎", "").replace("几何", "")
    return "几" in text


def _choice(text):
    if "还是" not in text:
        return False
    if "我还是" in text or "但还是" in text:
        return False
    return True


def _remember_lead(text):
    head = re.sub(r"^[\s请,，。]+", "", text)
    return head.startswith((
        "记住", "记下", "记一下", "记下来", "帮我记", "别忘", "不要忘", "提醒我",
    ))


class IntentPerceptron:

    def __init__(self):
        self.w = np.zeros(len(FEATURES), dtype=np.float64)
        self.b = 0.0

    def feat_map(self, raw):
        text = (raw or "").strip()
        if not text:
            values = {name: 0.0 for name in FEATURE_NAMES}
            values["empty"] = 1.0
            return values

        qmark = ("?" in text) or ("？" in text)
        end_qmark = text.endswith("?") or text.endswith("？")
        wh_what = _has(text, ("什么", "啥"))
        wh_how = _wh_how(text)
        wh_why = _has(text, ("为什么", "为何", "为啥"))
        wh_which = _wh_which(text)
        wh_qty = _wh_qty(text)
        yesno_ma = "吗" in text
        tail = text.rstrip("。.！!？?，, ")
        end_ne = tail.endswith("呢")
        a_not_a = _RE_A_NOT_A.search(text) is not None
        modal_q = (_RE_MODAL.search(text) is not None) or (_RE_MODAL_MA.search(text) is not None)
        choice_q = _choice(text)
        request = _has(text, _REQUEST)
        remember = _has(text, _REMEMBER)
        return {
            "qmark": float(qmark),
            "end_qmark": float(end_qmark),
            "wh_what": float(wh_what),
            "wh_how": float(wh_how),
            "wh_why": float(wh_why),
            "wh_which": float(wh_which),
            "wh_qty": float(wh_qty),
            "yesno_ma": float(yesno_ma),
            "end_ne": float(end_ne),
            "a_not_a": float(a_not_a),
            "modal_q": float(modal_q),
            "choice_q": float(choice_q),
            "request_info": float(request),
            "remember": float(remember),
            "remember_lead": float(_remember_lead(text)),
            "inform_you": float(_has(text, _INFORM)),
            "declarative_end": float((not qmark) and text.endswith(("。", "！", "!"))),
            "define_pattern": float(_has(text, _DEFINE)),
            "len_norm": min(len(text), 60) / 60.0,
            "empty": 0.0,
        }

    def feats(self, text):
        mapped = self.feat_map(text)
        return np.array([mapped[name] for name in FEATURE_NAMES], dtype=np.float64)

    def _errors(self, samples):
        wrong = 0
        for text, target in samples:
            pred = 1 if self._net(self.feats(text)) >= 0 else 0
            wrong += pred != target
        return wrong

    def _net(self, features):
        return float(self.w @ features + self.b)

    def fit(self, samples, epochs=80, lr=0.15):
        order = np.arange(len(samples))
        rng = np.random.default_rng(0)
        best_w, best_b, best_err = self.w.copy(), self.b, len(samples) + 1
        for _ in range(epochs):
            rng.shuffle(order)
            for i in order:
                text, target = samples[i]
                features = self.feats(text)
                pred = 1 if self._net(features) >= 0 else 0
                if pred != target:
                    delta = lr * (target - pred)
                    self.w += delta * features
                    self.b += delta
            err = self._errors(samples)
            if err < best_err:
                best_w, best_b, best_err = self.w.copy(), self.b, err
            if err == 0:
                break
        self.w, self.b = best_w, best_b
        return best_err

    def predict(self, text):
        net = self._net(self.feats(text))
        label = "query" if net >= 0 else "teach"
        prob_query = float(1 / (1 + np.exp(-np.clip(net, -30, 30))))
        conf = prob_query if label == "query" else 1 - prob_query
        return label, conf

    def explain(self, text, k=4):
        features = self.feats(text)
        contrib = self.w * features
        fired = [
            i for i, name in enumerate(FEATURE_NAMES)
            if features[i] >= 0.5 and abs(contrib[i]) > 1e-8
            and name not in ("len_norm", "empty")
        ]
        fired.sort(key=lambda i: abs(contrib[i]), reverse=True)
        cues = []
        for i in fired[:k]:
            cues.append({
                "name": FEATURE_NAMES[i],
                "zh": FEATURE_ZH[FEATURE_NAMES[i]],
                "x": float(features[i]),
                "w": float(self.w[i]),
                "contrib": float(contrib[i]),
            })
        return cues

    @classmethod
    def load(cls, npz_path):
        packed = np.load(npz_path, allow_pickle=True)
        if "features" not in packed.files:
            raise RuntimeError("intent.npz 仍是字 n-gram 词表，请重新运行 python -m app.train_intent")
        names = [str(item) for item in packed["features"]]
        if names != FEATURE_NAMES:
            raise RuntimeError("intent.npz 的特征与当前代码不一致，请重新训练")
        model = cls()
        model.w = np.asarray(packed["w"], dtype=np.float64)
        model.b = float(packed["b"])
        return model

    def save(self, npz_path):
        np.savez(
            npz_path,
            w=self.w,
            b=np.float64(self.b),
            features=np.array(FEATURE_NAMES, dtype=object),
        )
