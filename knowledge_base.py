# -*- coding: utf-8 -*-
"""
简易 RAG 模块：基于 jieba 分词 + TF-IDF 的轻量知识库检索
不依赖向量数据库，MVP 够用
"""
import math
import re
from collections import Counter

import jieba

from mock_data import KNOWLEDGE_BASE, PRODUCTS


def _tokenize(text: str) -> list[str]:
    """中文分词 + 去停用词"""
    stop_words = {"的", "了", "在", "是", "我", "有", "和", "就", "不", "人",
                  "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去",
                  "你", "会", "着", "没有", "看", "好", "自己", "这", "他", "她",
                  "吗", "吧", "呢", "啊", "哦", "嗯", "呀", "可以", "什么",
                  "怎么", "哪", "那", "这个", "那个", "还", "能", "想", "请问"}
    words = jieba.lcut(text)
    return [w.strip() for w in words if w.strip() and w not in stop_words and len(w) > 1]


class SimpleKB:
    """简易知识库，支持 FAQ 检索和商品信息检索"""

    def __init__(self):
        self.docs = []          # {"id", "title", "content", "category", "tokens"}
        self.product_docs = []  # 商品信息文档化
        self._build_index()

    def _build_index(self):
        # 索引知识库文档
        for kb in KNOWLEDGE_BASE:
            full_text = f"{kb['title']} {kb['content']}"
            self.docs.append({
                "id": kb["id"],
                "title": kb["title"],
                "content": kb["content"],
                "category": kb["category"],
                "tokens": _tokenize(full_text),
            })

        # 索引商品信息
        for sku_id, p in PRODUCTS.items():
            text = (
                f"{p['name']} {p['brand']} {p['category']} "
                f"卖点：{p.get('feature', '')} "
                f"适用：{p.get('suitable_for', '')} "
                f"用法：{p.get('usage', '')} "
                f"价格：{p.get('price', '')}元 "
                f"产地：{p.get('country_of_origin', '')} "
                f"规格：{p.get('specs', '')} "
                f"{' '.join(p.get('tags', []))}"
            )
            self.product_docs.append({
                "id": sku_id,
                "title": p["name"],
                "content": text,
                "category": "商品信息",
                "tokens": _tokenize(text),
            })

    def search(self, query: str, top_k: int = 3, category: str | None = None) -> list[dict]:
        """BM25-like 检索，返回最相关的 top_k 条"""
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        all_docs = self.docs + self.product_docs
        if category:
            all_docs = [d for d in all_docs if d["category"] == category]

        # 计算 IDF
        N = len(all_docs)
        df = Counter()
        for doc in all_docs:
            unique = set(doc["tokens"])
            for w in unique:
                df[w] += 1

        results = []
        for doc in all_docs:
            score = 0.0
            doc_tokens = doc["tokens"]
            doc_len = len(doc_tokens)
            avg_dl = sum(len(d["tokens"]) for d in all_docs) / max(N, 1)
            tf_map = Counter(doc_tokens)
            k1, b = 1.5, 0.75
            for qt in query_tokens:
                if qt in tf_map:
                    tf = tf_map[qt]
                    idf = math.log((N - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5) + 1)
                    score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / max(avg_dl, 1)))
            if score > 0:
                results.append({"score": score, **doc})

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def get_product(self, query: str) -> dict | None:
        """尝试从 query 中识别商品并返回商品详情"""
        query_lower = query.lower()
        for sku_id, p in PRODUCTS.items():
            if sku_id.lower() in query_lower or p["name"] in query:
                return p
        # 模糊匹配
        results = self.search(query, top_k=1, category="商品信息")
        if results and results[0]["score"] > 2.0:
            return PRODUCTS.get(results[0]["id"])
        return None


# 单例
kb = SimpleKB()
