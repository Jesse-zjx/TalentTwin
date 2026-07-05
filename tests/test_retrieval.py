"""检索(BM25 排序 + 重叠分)单测。"""

from src.tools.retrieval import DocRetriever, tokenize


def test_tokenize_mixed():
    toks = tokenize("我用 Python 做了 3 年数据清洗")
    assert "python" in toks and "3" in toks and any(len(t) == 2 for t in toks)  # 中文 bigram


def test_bm25_ranks_relevant_top():
    docs = ["3 年数据清洗与 ETL 管道经验", "教育: 计算机科学 本科",
            "技能: Python pandas SQL", "兴趣爱好: 篮球"]
    r = DocRetriever(docs)
    hits = r.retrieve("我有 3 年数据清洗经验", top_k=3)
    assert hits, "应有命中"
    assert "数据清洗" in hits[0].text          # 最相关片段排第一
    assert 0.0 <= hits[0].score <= 1.0          # 重叠分在 0~1(verifier 阈值用)
    assert hits[0].bm25 >= 0.0


def test_empty_query():
    r = DocRetriever(["abc"])
    assert r.retrieve("", top_k=3) == []
