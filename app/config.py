"""Runtime settings from the environment and an optional .env file."""

import os


class Config:
    def __init__(self, env_path=".env"):
        if os.path.exists(env_path):
            with open(env_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, value = line.split("=", 1)
                        os.environ.setdefault(key.strip(), value.strip())
        env = os.environ
        self.local_base_url = env.get("LOCAL_BASE_URL", "http://127.0.0.1:11434/v1")
        self.local_model = env.get("LOCAL_MODEL", "qwen2.5:3b")
        self.local_api_key = env.get("LOCAL_API_KEY", "ollama")
        self.top_k = int(env.get("TOP_K", 1))
        self.forget_lambda = float(env.get("FORGET_LAMBDA", 0.15))
        self.forget_thr = float(env.get("FORGET_THR", 0.2))
        self.answer_low = float(env.get("ANSWER_LOW", 0.15))
        self.answer_high = float(env.get("ANSWER_HIGH", 0.30))
        if self.answer_high < self.answer_low:
            self.answer_high = self.answer_low
        self.hopfield_beta = float(env.get("HOPFIELD_BETA", 8.0))
        self.hopfield_iters = int(env.get("HOPFIELD_ITERS", 6))
        self.clip_model = env.get("CLIP_MODEL", "OFA-Sys/chinese-clip-vit-base-patch16")
        # Leave the GPU to Ollama. Initializing CUDA in both processes returns 502.
        self.device = env.get("CLIP_DEVICE", "cpu")
