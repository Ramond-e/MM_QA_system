"""Answers from a local OpenAI-compatible model."""

import urllib.request

from openai import OpenAI


class Generator:
    def __init__(self, cfg):
        self.model = cfg.local_model
        self.base_url = cfg.local_base_url
        self.client = None
        self.init_error = ""
        try:
            import httpx
            # Ignore HTTP(S)_PROXY. A system proxy intercepts 127.0.0.1 and Ollama returns an empty 502.
            self.client = OpenAI(
                api_key=cfg.local_api_key,
                base_url=cfg.local_base_url,
                timeout=60.0,
                http_client=httpx.Client(timeout=60.0, trust_env=False),
            )
        except Exception as exc:
            self.init_error = "%s: %s" % (type(exc).__name__, exc)

    def ping(self):
        url = self.base_url.rstrip("/") + "/models"
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def stream(self, question, evidence, tier="high"):
        if self.client is None:
            raise RuntimeError(
                "本地生成客户端不可用（%s）。请安装与当前 httpx 匹配的 openai。"
                % self.init_error
            )
        image_note = "该证据附有图片。" if evidence.get("image_path") else ""
        context = "[1] %s（来源：%s）%s" % (evidence["text"], evidence["source"], image_note)
        caution = ""
        if tier == "mid":
            caution = (
                "这条证据只是记忆库中最接近的一条，不是精确命中。"
                "如果它没有回答问题，直接说明不确定，不要把无关内容说成答案。"
            )
        messages = [
            {"role": "system", "content":
             "只根据证据回答。答案必须包含证据原文里的事实，不能把问题原样再说一遍，最后再标 [1]。不要只写编号。"
             "问地点时，「放到了某处」或「放在某处」就表示在那里，直接回答在那里。"
             "问「完整图什么样子」「图不完整」「这张图是什么」时，证据原文就是完整图的内容，把证据原文写进答案。不要说证据没提供，不要复述问题，不要回答不确定。"
             "确认班级或物品名称时，证据里有这个名称，就写出证据原文，不要回答不确定。"
             "证据完全没有提到所问对象时，才回答：不确定 [1]。不要编造证据里没有的内容。"
             + caution},
            {"role": "user", "content": "证据：\n%s\n\n问题：%s" % (context, question)},
        ]
        last_error = None
        try:
            chunks = self.client.chat.completions.create(
                model=self.model, messages=messages, stream=True, temperature=0.2,
            )
            for chunk in chunks:
                piece = chunk.choices[0].delta.content
                if piece:
                    yield piece
            return
        except Exception as exc:
            last_error = exc
        raise RuntimeError(
            "无法连接本地 Ollama（%s）。请确认已执行 ollama serve，并已拉取 %s。"
            % (last_error, self.model)
        )

    def stream_open(self, question):
        if self.client is None:
            raise RuntimeError(
                "本地生成客户端不可用（%s）。请安装与当前 httpx 匹配的 openai。"
                % self.init_error
            )
        messages = [
            {"role": "system", "content":
             "知识库里没有能回答这个问题的记忆。请根据你自己的知识回答。"
             "不要写引用编号，不要出现 [1]。不知道就直接说不确定，不要编造出处。"},
            {"role": "user", "content": question},
        ]
        try:
            chunks = self.client.chat.completions.create(
                model=self.model, messages=messages, stream=True, temperature=0.2,
            )
            for chunk in chunks:
                piece = chunk.choices[0].delta.content
                if piece:
                    yield piece
            return
        except Exception as exc:
            last_error = exc
        raise RuntimeError(
            "无法连接本地 Ollama（%s）。请确认已执行 ollama serve，并已拉取 %s。"
            % (last_error, self.model)
        )
