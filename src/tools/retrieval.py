"""RAG 检索:BM25 排序 + token 重叠分(+ 可选向量重排)。

用途:verifier 的"RAG 简历↔回答一致性核验"——把候选人自述背景声明逐条到简历语料检索证据,
判 supported / contradicted / unmentioned。

两阶段检索:
1) 首选(first-stage):**BM25**(比纯重叠更稳健);返回的 `score` 仍是归一化 token 重叠分(0~1),
   供 verifier 的接地阈值使用(行为可控)。中英混合分词:英文按词,中文取 2-gram。
2) 可选重排(rerank="st"):对 BM25 候选做本地 sentence-transformers 向量余弦重排,
   缓解同义/改写导致的漏检;库未安装则自动回退 BM25(零依赖可复现)。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

# 向量重排模型缓存(按模型名);None=尚未尝试加载,False=加载失败(不再重试)
_ST_CACHE: dict = {}


def _load_st_model(model_name: str) -> Any:
    """惰性加载 sentence-transformers 模型;不可用返回 None(回退 BM25)。"""
    if model_name in _ST_CACHE:
        return _ST_CACHE[model_name]
    model = None
    try:
        from sentence_transformers import SentenceTransformer  # 可选依赖
        model = SentenceTransformer(model_name)
    except Exception:  # noqa: BLE001 —— 未安装/下载失败 → 回退 BM25
        model = None
    _ST_CACHE[model_name] = model
    return model

_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_+#.]*")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_CJK_RE = re.compile(r"[一-鿿]")


def tokenize(text: str) -> List[str]:
    """中英混合分词:英文/数字成词,中文取相邻 2-gram(+ 单字兜底)。"""
    if not text:
        return []
    text = text.lower()
    tokens: List[str] = []
    tokens += _WORD_RE.findall(text)
    tokens += _NUM_RE.findall(text)
    for run in re.findall(r"[一-鿿]+", text):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens += [run[i:i + 2] for i in range(len(run) - 1)]
    return tokens


def split_chunks(documents: List[str]) -> List[str]:
    """把文档切成检索片段(按空行/换行段落)。"""
    chunks: List[str] = []
    for doc in documents:
        for para in re.split(r"\n\s*\n|\r\n\s*\r\n", doc):
            for line in para.split("\n"):
                s = line.strip(" \t-*•·").strip()
                if len(s) >= 2:
                    chunks.append(s)
    return chunks


@dataclass
class RetrievedChunk:
    text: str
    score: float        # 归一化 token 重叠分(0~1)——verifier 接地阈值用
    bm25: float = 0.0   # BM25 排序分


class DocRetriever:
    """BM25 排序 + 重叠分的简易检索器。"""

    K1 = 1.5
    B = 0.75

    def __init__(self, documents: List[str], rerank: str = "", rerank_model: str = ""):
        self.rerank = (rerank or "").strip().lower()
        self.rerank_model = rerank_model or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        self.chunks = split_chunks(documents)
        self._toks = [tokenize(c) for c in self.chunks]
        self._sets = [set(t) for t in self._toks]
        self._len = [len(t) for t in self._toks]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        # IDF(BM25 形式)
        n = len(self.chunks)
        df: Counter = Counter()
        for s in self._sets:
            for t in s:
                df[t] += 1
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def _bm25(self, q_tokens: List[str], i: int) -> float:
        if not self._len or self._len[i] == 0:
            return 0.0
        tf = Counter(self._toks[i])
        dl = self._len[i]
        score = 0.0
        for t in q_tokens:
            if t not in tf:
                continue
            idf = self._idf.get(t, 0.0)
            f = tf[t]
            denom = f + self.K1 * (1 - self.B + self.B * dl / (self._avg or 1))
            score += idf * (f * (self.K1 + 1)) / (denom or 1)
        return score

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        q_tokens = [t for t in tokenize(query) if len(t) >= 2]
        if not q_tokens or not self.chunks:
            return []
        q_set = set(q_tokens)
        scored: List[Tuple[float, float, int]] = []  # (bm25, overlap, idx)
        for i, ctoks in enumerate(self._sets):
            if not ctoks:
                continue
            bm = self._bm25(q_tokens, i)
            overlap = len(q_set & ctoks)
            if bm <= 0 and overlap == 0:
                continue
            recall = overlap / len(q_set)
            precision = overlap / len(ctoks)
            ov = recall * 0.8 + precision * 0.2
            scored.append((bm, ov, i))
        # 主排序 BM25,次排序重叠分
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        # 可选:向量重排(在 BM25 候选池上做语义重排,缓解同义/改写漏检)
        if self.rerank == "st":
            reranked = self._vector_rerank(query, scored, top_k)
            if reranked is not None:
                return reranked
        return [RetrievedChunk(text=self.chunks[i], score=round(ov, 4), bm25=round(bm, 4))
                for bm, ov, i in scored[:top_k]]

    def _vector_rerank(self, query: str, scored: List[Tuple[float, float, int]],
                       top_k: int) -> Optional[List["RetrievedChunk"]]:
        """对 BM25 候选(取前 max(20, top_k*4) 个)做向量余弦重排;不可用则返回 None(回退)。"""
        model = _load_st_model(self.rerank_model)
        if model is None or not scored:
            return None
        pool = scored[: max(20, top_k * 4)]
        try:
            import numpy as np  # sentence-transformers 已依赖 numpy
            texts = [query] + [self.chunks[i] for _, _, i in pool]
            emb = model.encode(texts, normalize_embeddings=True)
            qv = np.asarray(emb[0])
            sims = [float(np.dot(qv, np.asarray(emb[k + 1]))) for k in range(len(pool))]
        except Exception:  # noqa: BLE001 —— 编码失败 → 回退 BM25
            return None
        order = sorted(range(len(pool)), key=lambda k: sims[k], reverse=True)
        out: List[RetrievedChunk] = []
        for k in order[:top_k]:
            bm, ov, i = pool[k]
            # score 仍保留 token 重叠分(verifier 接地阈值口径不变),bm25 位记录语义相似度供观测
            out.append(RetrievedChunk(text=self.chunks[i], score=round(ov, 4), bm25=round(sims[k], 4)))
        return out
