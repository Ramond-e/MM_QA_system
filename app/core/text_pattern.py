"""Bigram coverage used when CLIP text embeddings collapse into one direction.

Unigrams are ignored, as are tokens shared by most of the memories.
"""

import math

import torch

LEX_DIM = 4096
COMMON_SHARE = 0.75


def _tokens(text):
    chars = [ch.lower() for ch in text if ch.isalnum() or "\u4e00" <= ch <= "\u9fff"]
    return chars + [a + b for a, b in zip(chars, chars[1:])]


def _bucket(token, dim):
    digest = 2166136261
    for ch in token:
        digest ^= ord(ch)
        digest = (digest * 16777619) & 0xFFFFFFFF
    return digest % dim


def _raw(doc, df, n, dim):
    raw = torch.zeros(dim)
    counts = {}
    for gram in doc:
        if len(gram) < 2:  # 道 in 知道 would otherwise match 轨道.
            continue
        seen = df.get(gram, 0)
        if seen <= 0 or (n > 0 and seen / n >= COMMON_SHARE):
            continue
        counts[gram] = counts.get(gram, 0) + 1
    for gram, count in counts.items():
        idf = math.log((n + 1) / (df[gram] + 1))
        if idf <= 0:
            continue
        raw[_bucket(gram, dim)] += count * idf
    return raw


def lexical_patterns(texts, query, dim=LEX_DIM):
    docs = [_tokens(text) for text in texts]
    df = {}
    for doc in docs:
        for gram in set(doc):
            df[gram] = df.get(gram, 0) + 1
    n = len(texts)
    if not docs:
        return torch.zeros(0, dim), torch.zeros(dim), torch.zeros(0)

    raw = torch.stack([_raw(doc, df, n, dim) for doc in docs])
    raw_query = _raw(_tokens(query), df, n, dim)
    qn2 = float(raw_query.dot(raw_query))
    if qn2 == 0.0:
        coverage = torch.zeros(n)
        query_vec = raw_query
    else:
        coverage = torch.clamp((raw @ raw_query) / qn2, min=0.0, max=1.0)
        query_vec = raw_query / math.sqrt(qn2)
    norms = raw.norm(dim=1, keepdim=True)
    matrix = torch.zeros_like(raw)
    ok = norms.squeeze(1) > 0
    matrix[ok] = raw[ok] / norms[ok]
    return matrix, query_vec, coverage
