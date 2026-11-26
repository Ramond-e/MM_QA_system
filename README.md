# 基于类脑选择性注意与现代 Hopfield 联想记忆的学习–遗忘多模态问答系统

本地运行的多模态问答系统。知识库由对话写入，提问时经选择性注意与现代 Hopfield 网络检索，只保留一条证据，再交由本机模型生成答案。记忆强度按艾宾浩斯曲线随虚拟时间衰减。

意图由 Rosenblatt 感知器判断。文字向量与图片向量分开存储。界面、Chinese-CLIP 编码器和生成模型都在本机运行。编码器权重缓存完成后，演示无需联网。

## 功能

- 陈述句写入记忆，疑问句从记忆中检索。感知器只使用固定的语言线索，训练集里未出现的内容词不改变分类结果。界面可以将后续输入固定为教学或提问。
- 纯文字问题只检索文字通道。带图问题同时检索带图记忆；图像名次足够分开时采用图像通道，否则采用文字通道。
- 文字向量挤在同一方向时，检索改用问句二字组的覆盖率，避免第一步落入同一个伪吸引子。
- 强度低于遗忘阈值的记忆不参与检索。被选中的记忆会复述，强度回到 1。
- 匹配分为高、中、低三档。高档和中档必须依据该条证据回答，并在答案中标注 `[1]`。低档或没有可接受的记忆时，由生成模型依据自身知识回答，不添加引用。
- 知识库为空，或全部记忆都低于遗忘阈值时，系统提示先教学，不调用生成模型。
- 页面上的虚拟时钟以天为单位快进。中间栏显示视觉聚焦、Hopfield 激活、能量曲线和记忆强度。

## 处理流程

```text
输入
  -> 意图感知器（界面强制指定时跳过）
  -> 教学：Chinese-CLIP 编码后写入
  -> 提问：视觉注意 -> 编码 -> 遗忘过滤 -> Hopfield -> 一条证据 -> 本地生成
```

教学默认编码整张图片，文件以时间戳命名保存在 `data/images/`。句子中含有「铁轨」时，教学改用与提问相同的区域选择，只保存选中区域的向量；原图仍完整保存。

带图提问先计算 bottom-up 显著图，通道为亮度、红绿拮抗、蓝黄拮抗，以及四个朝向的 Gabor 能量，最多保留 5 个候选框。问句向量为每个候选框打分。前两名分差小于 `0.02` 时，改用纹理最强的一块。

记忆强度不写入磁盘，检索时计算：

```text
S = exp(−λ · max(0, t_now − t_anchor))
```

`t_anchor` 为最近一次复述时间；未曾复述时取写入时间。默认 `λ = 0.15`、遗忘阈值为 `0.2`，约 10.7 天后该记忆退出检索。14 天前写入且从未复述的记忆，强度约为 `0.12`。

仍在阈值以上的记忆进入现代 Hopfield 网络，迭代 6 次：

```text
ξ ← normalize(Mᵀ softmax(β s + log S))
```

图像通道，以及尚未挤在一起的文字向量中，`s` 是当前状态与各记忆的点积。文字向量的平均非对角余弦达到 `0.45` 时，`s` 改为问句二字组在该记忆中的覆盖率，`β` 至少提高到 `20`。能量采用 Ramsauer 等人的形式，曲线从更新前的查询能量开始记录。

最终保留一条记忆，得分为该记忆与吸引子的相似度乘以强度。相似度达到 `0.30` 为高档，达到 `0.15` 为中档，低于 `0.15` 不作为证据。中档会在提示中说明这条记忆只是最接近的一条。

带图时的通道选择顺序如下：

1. 文字结果高于低档，且问句用字更贴合该条文字时，采用文字通道。
2. 图像结果为高档，且第一名领先第二名至少 `0.08` 时，采用图像通道。这里比较的是名次分差。
3. 文字结果仍高于低档时，采用文字通道。
4. 图像前两名几乎相同，且二者都明显高于第三名时，仍采用图像通道，再以相似度乘强度决定取哪一条。
5. 其余情况不绑定记忆，改为开放回答。

## 环境要求

- Python 3.10 及以上。本仓库在 Windows 上使用 Python 3.12 与 3.13 运行过。
- [Ollama](https://ollama.com/)，生成模型为 `qwen2.5:3b`。
- GPU 可选。Chinese-CLIP 默认放在 CPU 上，以便 8 GB 显存留给 Ollama。

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
copy .env.example .env

ollama pull qwen2.5:3b
```

仅有 CPU 时，改用 CPU 版本的 PyTorch：

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Linux 与 macOS 使用 `source .venv/bin/activate` 激活环境，使用 `cp .env.example .env` 复制配置。

仓库已包含训练好的 `data/intent.npz`，无需先训练即可启动。首次启动会从 Hugging Face 下载 Chinese-CLIP，`pytorch_model.bin` 大于 700 MB。下载完成后，后续启动使用本地缓存。

## 启动

先启动 Ollama，再执行：

```powershell
uvicorn app.main:app --port 8000
```

在浏览器打开 <http://127.0.0.1:8000>。

## 使用

仓库已带有一份写入好的演示记忆，启动后可以直接提问。「清空」会删除这份记忆。知识库为空时，系统提示先教学，可点击「灌入演示知识」，或直接输入陈述句。

教学示例：`记住，海马体位于颞叶内侧。` 图片可选。提问示例：`海马体在哪里？` 或 `这张图里的红色物体能吃吗`。带图时，中间栏绘制候选框和选中区域。

来自记忆的答案带有 `[1]`。没有可接受记忆时，答案不包含引用标记。

「快进」推进虚拟时钟。被复述过的记忆衰减更慢。约 11 天未被复述的记忆退出检索，此后再问会提示重新教学。

「强制教学」和「强制提问」会覆盖感知器，直到改回「自动」。

「清空」删除全部记忆和 `data/images/` 中的图片，并将虚拟时钟归零。`examples/` 中的文件保持不变。

`examples/teach/` 是演示图片的原件。去掉扩展名后的文件名就是记忆文本。文件名开头的括号表示相对当前虚拟时钟的教学时间，例如 `（两天前）`、`（昨天）`、`（现在）`。没有括号时视为当前时刻。载入时还会写入成对的纯文本：一条标为 14 天前的过时陈述，以及一条标为当前的更正。

`examples/query/` 供手工提问使用，不会自动写入知识库。文件名是建议的问句。

编码器可用时，也可以在服务运行期间执行：

```powershell
python -m app.seed_demo
```

「灌入演示知识」调用同一入口。文本已经存在的条目会被跳过。

## 配置

将 `.env.example` 复制为 `.env`。未设置的项使用下表中的默认值。

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `LOCAL_BASE_URL` | `http://127.0.0.1:11434/v1` | Ollama 的 OpenAI 兼容接口地址 |
| `LOCAL_MODEL` | `qwen2.5:3b` | 生成模型名称 |
| `LOCAL_API_KEY` | `ollama` | 本地接口的占位密钥 |
| `FORGET_LAMBDA` | `0.15` | 艾宾浩斯衰减系数，单位为每天 |
| `FORGET_THR` | `0.2` | 低于该强度的记忆不参与检索 |
| `ANSWER_HIGH` | `0.30` | 高档阈值 |
| `ANSWER_LOW` | `0.15` | 中档阈值；低于该值时改为开放回答 |
| `HOPFIELD_BETA` | `8.0` | 联想锐度。字特征通道会提高到至少 20 |
| `HOPFIELD_ITERS` | `6` | Hopfield 迭代次数 |
| `CLIP_MODEL` | `OFA-Sys/chinese-clip-vit-base-patch16` | 图文编码器 |
| `CLIP_DEVICE` | `cpu` | 编码器设备。需要时可改为 `cuda` |

检索固定只保留一条证据。环境变量 `TOP_K` 会被读入，当前不参与选择。

虚拟时钟只存在于当前服务进程中。重启后时钟回到 0，已写入的时间戳仍然保留。以负偏移写入的演示记忆，重启后仍按与 0 的时间间隔计算强度。

`data/vectors.pt` 由默认的 Chinese-CLIP 权重生成。更换 `CLIP_MODEL` 后，需要清空知识库并重新载入。

## HTTP 接口

页面位于 `/`，静态文件位于 `/static/`。`POST /chat` 接收 `multipart/form-data`，字段为 `text`、可选的 `force`（`teach` 或 `query`）和可选的 `image`。响应为 SSE，事件名为 `learned`、`empty`、`viz`、`token`、`done`、`error`。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | 设备、编码器、Ollama、记忆条数、当前时钟 |
| `POST` | `/intent` | 只做意图分类。请求体：`{"text": "..."}` |
| `POST` | `/chat` | 教学或提问 |
| `GET` | `/memory` | 每条记忆的文本、图片和当前强度 |
| `POST` | `/seed` | 载入 `examples/teach` 和内置纯文本 |
| `POST` | `/reset` | 删除记忆、用户图片和时钟 |
| `GET` | `/clock` | 当前虚拟时间 |
| `POST` | `/clock/advance` | 请求体：`{"dt": 1}`，单位为天 |
| `GET` | `/imgfile?path=` | 读取 `data/images/` 下的文件。路径中的目录部分会被忽略 |

## 目录

```text
app/                  服务端。入口为 app/main.py
  core/               感知器、注意、编码器、Hopfield、遗忘与生成
  train_intent.py     训练意图感知器
  verify_intent.py    交叉验证与训练集外句子
  verify_core.py      不加载 Chinese-CLIP 的机制检查
  seed_demo.py        将 examples/teach 写入知识库
data/
  intent_dataset.jsonl
  intent.npz          已训练权重，启动时必需
  knowledge.json      已写入的演示记忆
  vectors.pt          这些记忆的文字向量和图片向量
  images/             演示记忆引用的图片
examples/
  teach/              演示图片原件，文件名即记忆文本
  query/              手工提问图片，不自动入库
frontend/             页面、样式、脚本，以及随仓库提供的 ECharts
.env.example
requirements.txt
```

`examples/teach/` 是原件。载入时，图片被复制到 `data/images/`，文本和向量写入 `data/knowledge.json` 与 `data/vectors.pt`。服务启动时加载的是这三份文件。

请勿提交 `.venv/`。虚拟环境绑定当前操作系统和 Python 版本，换一台机器后无法直接使用。依赖通过 `requirements.txt` 重新安装。`.gitignore` 还排除了 `__pycache__/`、`.env`，以及写入中断时留下的 `data/knowledge.json.tmp`。请使用 Git 提交。通过 GitHub 网页上传整个项目文件夹时，虚拟环境也会被包含进去。

## 测试

```powershell
python -m app.train_intent
python -m app.verify_intent
python -m app.verify_core
```

`train_intent` 将 `data/intent_dataset.jsonl`（261 条）按 80/20 划分，打印留出集准确率，再用全量数据训练并覆盖 `data/intent.npz`。特征向量为 20 维语言线索，不使用字 n-gram 词表。留出集准确率的预期不低于 0.90。

`verify_intent` 做 5 折交叉验证，再评估训练文件以外的句子。任一项低于 0.90 时以非零状态退出。

`verify_core` 不加载 Chinese-CLIP。它检查引用标记、复述时间落盘、Hopfield 召回、字特征回退、图像名次分差和显著性候选框。

## 故障排查

**无法连接 Ollama。** 执行 `ollama serve`，并确认已执行 `ollama pull qwen2.5:3b`。生成请求直连 `127.0.0.1`，不经过系统代理。

**`intent.npz` 与当前特征不一致。** 在仓库根目录执行 `python -m app.train_intent`。

**编码器加载失败。** `GET /health` 的 `encoder_error` 给出原因。常见情况是未安装 PyTorch，或 Hugging Face 权重未下载完成。缓存中大于 700 MB 的 `pytorch_model.bin` 会被直接使用。

**显存不足。** 保持 `CLIP_DEVICE=cpu`。生成模型为 3B，编码按单条处理。

**演示知识载入失败。** 编码器必须已经加载成功。编码器不可用时，`POST /seed` 返回 503。
