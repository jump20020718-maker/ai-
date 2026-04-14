from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import jieba

from llm_router import LLMTarget, build_llm_router
from llm_support import ZhipuLLMRuntime


SCENE_LABELS = {
    "compatibility": "安装与兼容",
    "installation": "安装条件",
    "warranty": "保修地域",
    "damage": "签收破损",
    "price": "降价争议",
    "logistics": "履约 / 物流",
    "recommendation": "售前导购",
    "complaint": "投诉升级",
    "general": "事实问答",
}

SLOT_LABELS = {
    "sku_id": "SKU / 型号",
    "country_of_use": "使用国家 / 地区",
    "household_voltage_frequency": "家庭电压 / 频率",
    "plug_type": "插头类型",
    "installation_space": "安装空间",
    "water_drain_available": "进出水条件",
    "ventilation_clearance": "散热 / 通风条件",
    "purchase_region": "购买地区",
    "usage_region": "使用地区",
    "invoice": "发票",
    "serial_number": "序列号",
    "order_id": "订单号",
    "signoff_time": "签收时间",
    "damage_photos": "破损照片",
    "unboxing_video": "开箱视频",
    "order_time": "下单时间",
    "price_gap": "价差",
    "campaign_type": "活动类型",
}

MISSING_SLOT_PROMPTS = {
    "sku_id": "把具体型号或 SKU 发我，例如 `DELO-Bean-US-2027` 或 `SKU-DELO-Bean-US`。",
    "country_of_use": "告诉我机器实际使用的国家 / 地区，例如美国、英国、日本。",
    "household_voltage_frequency": "告诉我家里的电压 / 频率，例如 `120V/60Hz` 或 `220-240V/50Hz`。",
    "plug_type": "告诉我插座类型，例如 `Type A/B`、`Type G`、`Type C/F/E`。",
    "installation_space": "告诉我安装方式和空间尺寸，例如台面摆放、柜体宽深高。",
    "water_drain_available": "告诉我现场是否有进水 / 排水条件，可以直接回 `有`、`没有`。",
    "ventilation_clearance": "告诉我是否能预留散热空间，至少说一下上方和后方余量。",
    "purchase_region": "告诉我购买地区，例如美国站购买、英国站购买。",
    "usage_region": "告诉我实际使用地区，例如在英国用、带去日本用。",
    "invoice": "告诉我是否有发票，可以直接回 `有发票` / `没有发票`。",
    "serial_number": "把机器序列号发我，或者至少告诉我是否能提供序列号。",
    "order_id": "把订单号发我，我先帮你把订单和物流事实拉出来。",
    "signoff_time": "告诉我签收时间，或者在右侧证据台里补上签收时间。",
    "damage_photos": "请先上传外箱三面、破损点和开箱照片。",
    "unboxing_video": "如果有开箱视频，请一起上传；没有的话也请明确告诉我。",
    "order_time": "告诉我下单时间，或者把订单号给我，我来反查。",
    "price_gap": "告诉我现在差了多少钱，或者给我订单号我来比对当前价。",
    "campaign_type": "告诉我是日常价、活动价、会员价还是大促切换。",
}

QUICK_PROMPTS = [
    "DELO-Bean-US-2027 在美国能直接用吗？家里是 120V/60Hz，插座 Type A/B。",
    "我准备把 DELO-Steam-EU-2028 带去日本用，可以只买转接头吗？",
    "订单 ORD-240402 刚签收发现外箱破损，我应该先补哪些证据？",
    "这台机器在美国买、带去英国用，还能保修吗？我有发票。",
    "ORD-240403 现在比我买的时候便宜了 500 元，可以补差吗？",
]

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'/_\-]+")
VOLT_FREQ_RE = re.compile(r"(\d{2,3}(?:-\d{2,3})?\s*V(?:\s*/\s*\d{2,3}(?:/\d{2,3})?\s*Hz)?)", re.I)
HERTZ_RE = re.compile(r"(\d{2,3}(?:/\d{2,3})?\s*Hz)", re.I)
PLUG_RE = re.compile(r"(Type\s*[A-Z](?:/[A-Z](?:/[A-Z])?)?)", re.I)
ORDER_RE = re.compile(r"\bORD[-\dA-Z]+\b", re.I)
SERIAL_RE = re.compile(r"(?:序列号|serial number|SN)[:：\s]*([A-Z0-9\-]{6,})", re.I)
PRICE_GAP_RE = re.compile(r"(\d{2,5})\s*元")
DATE_RE = re.compile(r"(\d{4}-\d{1,2}-\d{1,2}(?:\s+\d{1,2}:\d{2})?)")

REGION_ALIASES = {
    "美国": "US",
    "英国": "UK",
    "日本": "JP",
    "欧盟": "EU",
    "欧洲": "EU",
    "加拿大": "CA",
    "澳大利亚": "AU",
    "新加坡": "SG",
    "阿联酋": "AE",
    "阿布扎比": "AE",
    "迪拜": "AE",
    "中国": "CN",
}

ANGRY_KEYWORDS = ("投诉", "差评", "维权", "举报", "离谱", "律师", "平台申诉", "很生气")
ANXIOUS_KEYWORDS = ("着急", "尽快", "还没", "什么时候", "一直", "快点", "怎么还")
HESITANT_KEYWORDS = ("能不能", "适合吗", "怕", "担心", "犹豫", "值不值")


@dataclass
class SessionState:
    session_id: str
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    history: list[dict[str, Any]] = field(default_factory=list)
    slots: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=lambda: {"files": [], "structured": {}})
    current_scene: str = "general"
    last_response: dict[str, Any] | None = None
    last_trace: dict[str, Any] = field(default_factory=dict)
    last_llm_route: dict[str, Any] = field(default_factory=dict)


class CustomerServiceOrchestrator:
    def __init__(self, db_path: Path | str, llm_runtime: ZhipuLLMRuntime | None = None):
        self.base_dir = Path(__file__).resolve().parent
        self.db_path = Path(db_path)
        self.upload_dir = self.base_dir / "data" / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.llm_router = build_llm_router()
        self.llm_runtime = llm_runtime or ZhipuLLMRuntime()

        self.sessions: dict[str, SessionState] = {}
        self.handoff_queue: list[dict[str, Any]] = []
        self.metrics = {
            "sessions_started": 0,
            "messages_total": 0,
            "evidence_requests": 0,
            "auto_resolved": 0,
            "handoff_count": 0,
            "scene_counts": Counter(),
            "handoff_reasons": Counter(),
        }

        self.products: dict[str, dict[str, Any]] = {}
        self.models: dict[str, dict[str, Any]] = {}
        self.docs_by_id: dict[str, dict[str, Any]] = {}
        self.docs_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.docs_by_sku_type: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.docs_by_brand_type: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.docs_by_category_type: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.chunks: list[dict[str, Any]] = []
        self.df_counter: Counter[str] = Counter()
        self.avg_doc_len = 1.0
        self.policy_rules: dict[str, dict[str, Any]] = {}
        self.data_summary: dict[str, Any] = {}
        self.eval_topics: list[dict[str, Any]] = []

        self._load_data()
        self.orders = self._build_mock_orders()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _load_data(self) -> None:
        conn = self._connect()
        try:
            for row in conn.execute("SELECT * FROM products"):
                raw = json.loads(row["raw_json"])
                product = {
                    "sku_id": row["sku_id"],
                    "brand": row["brand"],
                    "category": row["category"],
                    "model": row["model"],
                    "product_name": row["product_name"],
                    "target_region": row["target_region"],
                    "rated_voltage": row["rated_voltage"],
                    "rated_frequency": row["rated_frequency"],
                    "plug_type": row["plug_type"],
                    "dimensions": row["dimensions"],
                    "install_requirements": row["install_requirements"],
                    "risk_level": row["risk_level"],
                    "warranty_mode": row["warranty_mode"],
                    "warranty_note": row["warranty_note"],
                    "support_topics": row["support_topics"],
                    "raw": raw,
                }
                self.products[product["sku_id"]] = product
                if product["model"]:
                    self.models[str(product["model"]).upper()] = product

            for row in conn.execute("SELECT * FROM knowledge_docs"):
                raw = json.loads(row["raw_json"])
                doc = {
                    "doc_id": row["doc_id"],
                    "doc_type": row["doc_type"],
                    "title": row["title"],
                    "priority_topic": row["priority_topic"] or "",
                    "risk_level": row["risk_level"] or "",
                    "sku_id": row["sku_id"] or "",
                    "brand": row["brand"] or "",
                    "category": row["category"] or "",
                    "model": row["model"] or "",
                    "raw": raw,
                }
                self.docs_by_id[doc["doc_id"]] = doc
                self.docs_by_type[doc["doc_type"]].append(doc)
                if doc["sku_id"]:
                    self.docs_by_sku_type[(doc["sku_id"], doc["doc_type"])].append(doc)
                if doc["brand"]:
                    self.docs_by_brand_type[(doc["brand"], doc["doc_type"])].append(doc)
                if doc["category"]:
                    self.docs_by_category_type[(doc["category"], doc["doc_type"])].append(doc)

            for row in conn.execute("SELECT * FROM doc_chunks"):
                doc = self.docs_by_id.get(row["doc_id"])
                if not doc:
                    continue
                tokens = self._tokenize(row["chunk_text"])
                self.chunks.append(
                    {
                        "chunk_id": row["chunk_id"],
                        "doc_id": row["doc_id"],
                        "doc_type": row["doc_type"],
                        "topic": row["topic"] or "",
                        "risk_level": row["risk_level"] or "",
                        "sku_id": row["sku_id"] or "",
                        "title": doc["title"],
                        "brand": doc["brand"],
                        "category": doc["category"],
                        "text": row["chunk_text"],
                        "tokens": tokens,
                    }
                )
                for token in set(tokens):
                    self.df_counter[token] += 1

            self.avg_doc_len = sum(len(chunk["tokens"]) for chunk in self.chunks) / max(len(self.chunks), 1)

            for row in conn.execute("SELECT * FROM policy_rules"):
                self.policy_rules[row["scene_code"]] = {
                    "scene_code": row["scene_code"],
                    "title": row["title"],
                    "required_slots": json.loads(row["required_slots_json"]),
                    "required_doc_types": json.loads(row["required_doc_types_json"]),
                    "boundary": row["boundary"],
                    "manual_review_triggers": json.loads(row["manual_review_triggers_json"]),
                }

            self.data_summary = {
                "products": conn.execute("SELECT COUNT(*) AS count FROM products").fetchone()["count"],
                "knowledge_docs": conn.execute("SELECT COUNT(*) AS count FROM knowledge_docs").fetchone()["count"],
                "doc_chunks": conn.execute("SELECT COUNT(*) AS count FROM doc_chunks").fetchone()["count"],
                "eval_cases": conn.execute("SELECT COUNT(*) AS count FROM eval_cases").fetchone()["count"],
                "field_specs": conn.execute("SELECT COUNT(*) AS count FROM field_specs").fetchone()["count"],
                "brands": conn.execute("SELECT COUNT(DISTINCT brand) AS count FROM products").fetchone()["count"],
                "categories": conn.execute("SELECT COUNT(DISTINCT category) AS count FROM products").fetchone()["count"],
            }

            topic_rows = conn.execute(
                """
                SELECT priority_topic, COUNT(*) AS count
                FROM eval_cases
                GROUP BY priority_topic
                ORDER BY count DESC
                """
            ).fetchall()
            self.eval_topics = [{"topic": row["priority_topic"], "count": row["count"]} for row in topic_rows]
        finally:
            conn.close()

    def _build_mock_orders(self) -> dict[str, dict[str, Any]]:
        preferred_skus = [
            "SKU-DELO-Bean-US",
            "SKU-DELO-Steam-EU",
            "SKU-JURA-Bean-US",
            "SKU-SMEG-Toast-UK",
        ]
        chosen_products = [self.products[sku] for sku in preferred_skus if sku in self.products]
        if len(chosen_products) < 4:
            chosen_products.extend(
                product for product in self.products.values() if product not in chosen_products
            )
        chosen_products = chosen_products[:4]

        orders: dict[str, dict[str, Any]] = {}
        templates = [
            {
                "order_id": "ORD-240401",
                "status": "清关中",
                "order_time": "2026-04-06 09:12",
                "paid_price": 8990,
                "current_price": 8990,
                "campaign_type": "日常价",
                "purchase_region": "US",
                "usage_region": "US",
                "invoice": "Y",
                "serial_number": "SNDELO240401",
                "tracking_no": "TRK-240401-US",
                "logistics_nodes": [
                    {"time": "2026-04-07 11:20", "desc": "仓库已出库"},
                    {"time": "2026-04-09 15:40", "desc": "跨境航班已起飞"},
                    {"time": "2026-04-11 08:30", "desc": "口岸清关中"},
                ],
            },
            {
                "order_id": "ORD-240402",
                "status": "已签收",
                "order_time": "2026-04-08 13:42",
                "paid_price": 7690,
                "current_price": 7390,
                "campaign_type": "春促",
                "purchase_region": "EU",
                "usage_region": "EU",
                "invoice": "Y",
                "serial_number": "SNDELO240402",
                "tracking_no": "TRK-240402-EU",
                "delivered_at": "2026-04-12 14:30",
                "logistics_nodes": [
                    {"time": "2026-04-09 09:15", "desc": "仓库已出库"},
                    {"time": "2026-04-10 18:20", "desc": "目的国落地完成"},
                    {"time": "2026-04-12 14:30", "desc": "已签收"},
                ],
            },
            {
                "order_id": "ORD-240403",
                "status": "已签收",
                "order_time": "2026-04-07 18:20",
                "paid_price": 10590,
                "current_price": 10090,
                "campaign_type": "会员专享",
                "purchase_region": "US",
                "usage_region": "US",
                "invoice": "Y",
                "serial_number": "SNJURA240403",
                "tracking_no": "TRK-240403-US",
                "delivered_at": "2026-04-10 19:10",
                "logistics_nodes": [
                    {"time": "2026-04-08 12:10", "desc": "仓库已出库"},
                    {"time": "2026-04-09 20:10", "desc": "航班落地并转运"},
                    {"time": "2026-04-10 19:10", "desc": "已签收"},
                ],
            },
            {
                "order_id": "ORD-240404",
                "status": "已签收",
                "order_time": "2026-03-26 10:00",
                "paid_price": 4590,
                "current_price": 4390,
                "campaign_type": "新品价",
                "purchase_region": "UK",
                "usage_region": "AE",
                "invoice": "N",
                "serial_number": "SNSMEG240404",
                "tracking_no": "TRK-240404-UK",
                "delivered_at": "2026-03-30 16:05",
                "logistics_nodes": [
                    {"time": "2026-03-27 09:10", "desc": "仓库已出库"},
                    {"time": "2026-03-28 20:35", "desc": "跨境运输中"},
                    {"time": "2026-03-30 16:05", "desc": "已签收"},
                ],
            },
        ]

        for template, product in zip(templates, chosen_products):
            orders[template["order_id"]] = {
                **template,
                "sku_id": product["sku_id"],
                "brand": product["brand"],
                "category": product["category"],
                "model": product["model"],
                "product_name": product["product_name"],
            }
        return orders

    def _get_session(self, session_id: str) -> SessionState:
        if session_id not in self.sessions:
            self.sessions[session_id] = SessionState(session_id=session_id)
            self.metrics["sessions_started"] += 1
        return self.sessions[session_id]

    def reset_session(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)
        self.handoff_queue = [item for item in self.handoff_queue if item["session_id"] != session_id]

    def bootstrap(self) -> dict[str, Any]:
        readiness = self._docs_readiness()
        return {
            "welcome_message": "我是跨境进口家电 AI 客服工作台。兼容、安装、保修、签收破损这类高风险问题，我会先核事实、再给结论。",
            "quick_prompts": QUICK_PROMPTS,
            "data_summary": self.data_summary,
            "readiness": readiness,
            "llm_routing": self.llm_router.route_snapshot(),
            "provider_health": self.llm_router.health_summary(),
            "overview": self.admin_overview(),
        }

    def admin_overview(self) -> dict[str, Any]:
        doc_status = self._docs_readiness()
        scene_counts = self.metrics["scene_counts"]
        scene_series = [
            {"scene": SCENE_LABELS.get(scene, scene), "count": count}
            for scene, count in scene_counts.most_common()
        ]
        total_sessions = max(self.metrics["sessions_started"], 1)
        active_sessions = len(self.sessions)
        awaiting_evidence = sum(
            1
            for session in self.sessions.values()
            if session.last_response and session.last_response.get("missing_slots")
        )
        auto_rate = round(self.metrics["auto_resolved"] / total_sessions * 100, 1)
        knowledge_ready = max(0, self.data_summary.get("knowledge_docs", 0) - doc_status["pending_total"])
        readiness_rate = round(knowledge_ready / max(self.data_summary.get("knowledge_docs", 1), 1) * 100, 1)
        return {
            "cards": [
                {"label": "已接入 SKU", "value": self.data_summary.get("products", 0)},
                {"label": "知识文档", "value": self.data_summary.get("knowledge_docs", 0)},
                {"label": "评测集", "value": self.data_summary.get("eval_cases", 0)},
                {"label": "待收真实文档", "value": doc_status["pending_total"]},
                {"label": "当前人工队列", "value": len(self.handoff_queue)},
                {"label": "自动闭环会话", "value": self.metrics["auto_resolved"]},
            ],
            "scene_series": scene_series or [{"scene": "尚无实时会话", "count": 0}],
            "headline": {
                "title": "客服运营总览",
                "subtitle": "聚焦会话效率、证据完备度、人工接管与知识就绪度。",
            },
            "kpi_cards": [
                {"label": "累计会话", "value": self.metrics["sessions_started"], "hint": "已进入系统的会话数"},
                {"label": "自动闭环率", "value": f"{auto_rate}%", "hint": "无需人工接管且完成答复"},
                {"label": "人工接管队列", "value": len(self.handoff_queue), "hint": "当前待人工处理"},
                {"label": "待补证据会话", "value": awaiting_evidence, "hint": "仍需图片 / 视频 / 单据"},
                {"label": "在线会话", "value": active_sessions, "hint": "当前内存中的活跃 session"},
                {"label": "知识就绪度", "value": f"{readiness_rate}%", "hint": "真实文档替换进度"},
            ],
            "handoff_queue": self.handoff_queue[:5],
            "handoff_reasons": [
                {"reason": reason, "count": count}
                for reason, count in self.metrics["handoff_reasons"].most_common(5)
            ],
            "doc_status": doc_status,
            "eval_topics": self.eval_topics[:6],
            "commerce_panels": {
                "service": [
                    {"label": "已接入 SKU", "value": self.data_summary.get("products", 0)},
                    {"label": "知识文档", "value": self.data_summary.get("knowledge_docs", 0)},
                    {"label": "文档切片", "value": self.data_summary.get("doc_chunks", 0)},
                    {"label": "评测样例", "value": self.data_summary.get("eval_cases", 0)},
                ],
                "ops": [
                    {"label": "消息总量", "value": self.metrics["messages_total"]},
                    {"label": "证据请求次数", "value": self.metrics["evidence_requests"]},
                    {"label": "自动闭环会话", "value": self.metrics["auto_resolved"]},
                    {"label": "真实文档待补", "value": doc_status["pending_total"]},
                ],
            },
            "llm_routing": self.llm_router.route_snapshot(),
            "provider_health": self.llm_router.health_summary(),
            "recent_sessions": self._recent_sessions(),
        }

    def _recent_sessions(self) -> list[dict[str, Any]]:
        def last_user_message(session: SessionState) -> str:
            for item in reversed(session.history):
                if item.get("role") == "user":
                    return item.get("content", "")[:60]
            return ""

        rows = []
        for session in sorted(self.sessions.values(), key=lambda item: item.created_at, reverse=True)[:6]:
            last_response = session.last_response or {}
            rows.append(
                {
                    "session_id": session.session_id,
                    "scene": SCENE_LABELS.get(session.current_scene, session.current_scene),
                    "status": "人工接管" if last_response.get("handoff", {}).get("needed") else "处理中",
                    "summary": last_user_message(session) or "暂无用户消息",
                    "attachments": len(session.evidence.get("files", [])),
                    "updated_at": session.history[-1]["timestamp"] if session.history else session.created_at,
                }
            )
        return rows

    def _docs_readiness(self) -> dict[str, Any]:
        conn = self._connect()
        try:
            status_rows = conn.execute(
                """
                SELECT status, COUNT(*) AS count
                FROM real_doc_checklist
                GROUP BY status
                ORDER BY count DESC
                """
            ).fetchall()
            topic_rows = conn.execute(
                """
                SELECT priority_topic, COUNT(*) AS count
                FROM real_doc_checklist
                GROUP BY priority_topic
                ORDER BY count DESC
                LIMIT 5
                """
            ).fetchall()
            pending_total = conn.execute(
                """
                SELECT COUNT(*) AS count
                FROM real_doc_checklist
                WHERE status IN ('待收集', '待替换', '待补充')
                """
            ).fetchone()["count"]
        finally:
            conn.close()

        return {
            "pending_total": pending_total,
            "status_breakdown": [{"status": row["status"], "count": row["count"]} for row in status_rows],
            "top_topics": [{"topic": row["priority_topic"], "count": row["count"]} for row in topic_rows],
        }

    def _tokenize(self, text: str) -> list[str]:
        text = text or ""
        ascii_tokens = [token.upper() for token in TOKEN_RE.findall(text)]
        chinese_tokens = [
            token.strip()
            for token in jieba.lcut(text)
            if token.strip() and len(token.strip()) > 1 and not token.strip().isdigit()
        ]
        return ascii_tokens + chinese_tokens

    def _bm25_search(
        self,
        query: str,
        *,
        top_k: int = 4,
        doc_types: list[str] | None = None,
        sku_id: str | None = None,
        brand: str | None = None,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []
        candidates = self.chunks
        if doc_types:
            candidates = [chunk for chunk in candidates if chunk["doc_type"] in doc_types]
        if sku_id:
            candidates = [chunk for chunk in candidates if chunk["sku_id"] == sku_id]
        if brand:
            candidates = [chunk for chunk in candidates if chunk["brand"] == brand]
        if category:
            candidates = [chunk for chunk in candidates if chunk["category"] == category]
        if not candidates:
            return []

        total_docs = len(candidates)
        results = []
        for chunk in candidates:
            tf_counter = Counter(chunk["tokens"])
            doc_len = len(chunk["tokens"]) or 1
            score = 0.0
            for token in query_tokens:
                if token not in tf_counter:
                    continue
                df = self.df_counter.get(token, 0)
                idf = math.log((total_docs - df + 0.5) / (df + 0.5) + 1)
                tf = tf_counter[token]
                k1, b = 1.6, 0.75
                score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / max(self.avg_doc_len, 1)))
            if score > 0:
                results.append(
                    {
                        "score": score,
                        "doc_id": chunk["doc_id"],
                        "doc_type": chunk["doc_type"],
                        "title": chunk["title"],
                        "excerpt": chunk["text"][:340],
                    }
                )
        results.sort(key=lambda item: item["score"], reverse=True)
        deduped: list[dict[str, Any]] = []
        seen_doc_ids = set()
        for item in results:
            if item["doc_id"] in seen_doc_ids:
                continue
            seen_doc_ids.add(item["doc_id"])
            deduped.append(item)
            if len(deduped) >= top_k:
                break
        return deduped

    def _detect_scene(self, text: str) -> str:
        lowered = text.lower()
        if any(keyword in text for keyword in ("投诉", "申诉", "律师", "举报", "平台介入")):
            return "complaint"
        if any(keyword in text for keyword in ("破损", "碎", "外箱", "开箱", "签收", "漏件", "损坏")):
            return "damage"
        if any(keyword in text for keyword in ("补差", "保价", "降价", "便宜了", "价差")):
            return "price"
        if any(keyword in text for keyword in ("保修", "联保", "维修", "发票", "序列号", "warranty")):
            return "warranty"
        if any(keyword in text for keyword in ("安装", "嵌入", "排水", "进水", "散热", "柜体")):
            return "installation"
        if any(keyword in text for keyword in ("电压", "频率", "插头", "能用吗", "直接用", "转接头", "兼容")):
            return "compatibility"
        if any(keyword in text for keyword in ("物流", "清关", "发货", "到哪", "派送", "运输")) or ORDER_RE.search(text):
            return "logistics"
        if any(keyword in lowered for keyword in ("推荐", "哪个好", "适合", "选哪台", "买哪款")):
            return "recommendation"
        return "general"

    def _detect_emotion(self, text: str) -> str:
        if any(keyword in text for keyword in ANGRY_KEYWORDS):
            return "angry"
        if any(keyword in text for keyword in ANXIOUS_KEYWORDS):
            return "anxious"
        if any(keyword in text for keyword in HESITANT_KEYWORDS):
            return "hesitant"
        return "neutral"

    def _extract_slots(self, text: str, state: SessionState, scene: str) -> dict[str, Any]:
        slots = dict(state.evidence.get("structured", {}))
        slots.update(state.slots)

        product = self._match_product(text)
        if product:
            slots.setdefault("sku_id", product["sku_id"])
            slots.setdefault("brand", product["brand"])
            slots.setdefault("category", product["category"])
            slots.setdefault("model", product["model"])
            slots.setdefault("product_name", product["product_name"])

        if match := ORDER_RE.search(text):
            slots["order_id"] = match.group(0).upper()
        if match := VOLT_FREQ_RE.search(text):
            slots["household_voltage_frequency"] = re.sub(r"\s+", "", match.group(1).upper())
        elif match := HERTZ_RE.search(text):
            existing_voltage = slots.get("household_voltage_frequency", "")
            slots["household_voltage_frequency"] = f"{existing_voltage}/{re.sub(r'\s+', '', match.group(1).upper())}".strip("/")
        if match := PLUG_RE.search(text):
            slots["plug_type"] = re.sub(r"\s+", " ", match.group(1)).replace("type", "Type").strip()
        if match := SERIAL_RE.search(text):
            slots["serial_number"] = match.group(1).upper()
        if "有发票" in text:
            slots["invoice"] = "Y"
        if "没有发票" in text or "没发票" in text:
            slots["invoice"] = "N"
        if "有视频" in text or "开箱视频" in text:
            slots["unboxing_video"] = "Y"
        if "有照片" in text or "破损照片" in text:
            slots["damage_photos"] = "Y"

        for alias, code in REGION_ALIASES.items():
            if alias not in text:
                continue
            if re.search(rf"(带去|在|拿到){re.escape(alias)}用", text):
                slots["country_of_use"] = code
                slots["usage_region"] = code
            elif re.search(rf"在{re.escape(alias)}能", text):
                slots["country_of_use"] = code
            elif re.search(rf"{re.escape(alias)}主要市场", text):
                slots["country_of_use"] = code
            elif re.search(rf"{re.escape(alias)}站购买|在{re.escape(alias)}买|从{re.escape(alias)}买", text):
                slots["purchase_region"] = code
            elif scene in {"compatibility", "installation"} and "country_of_use" not in slots:
                slots["country_of_use"] = code

        if match := DATE_RE.search(text):
            date_value = match.group(1)
            slots.setdefault("signoff_time", date_value)
            slots.setdefault("order_time", date_value)
        if "台面" in text or "countertop" in text.lower():
            slots["installation_space"] = "台面摆放"
        if "嵌入" in text:
            slots["installation_space"] = "嵌入式"
        if any(keyword in text for keyword in ("有进水", "有排水", "进水排水都有")):
            slots["water_drain_available"] = "Y"
        if any(keyword in text for keyword in ("没进水", "没有进水", "没有排水", "无排水")):
            slots["water_drain_available"] = "N"
        if "散热" in text or "预留" in text:
            slots["ventilation_clearance"] = text
        if match := PRICE_GAP_RE.search(text):
            slots["price_gap"] = match.group(1)
        if any(keyword in text for keyword in ("618", "双11", "黑五", "春促", "会员")):
            slots["campaign_type"] = next(
                (keyword for keyword in ("618", "双11", "黑五", "春促", "会员") if keyword in text),
                "活动价",
            )

        if order_id := slots.get("order_id"):
            order = self.orders.get(order_id)
            if order:
                slots.setdefault("sku_id", order["sku_id"])
                slots.setdefault("brand", order["brand"])
                slots.setdefault("category", order["category"])
                slots.setdefault("product_name", order["product_name"])
                slots.setdefault("purchase_region", order.get("purchase_region"))
                slots.setdefault("usage_region", order.get("usage_region"))
                slots.setdefault("order_time", order.get("order_time"))
                slots.setdefault("invoice", order.get("invoice"))
                slots.setdefault("serial_number", order.get("serial_number"))
                slots.setdefault("signoff_time", order.get("delivered_at"))

        return {key: value for key, value in slots.items() if value not in (None, "")}

    def _match_product(self, text: str) -> dict[str, Any] | None:
        upper_text = text.upper()
        for sku_id, product in self.products.items():
            if sku_id.upper() in upper_text:
                return product
        for model, product in self.models.items():
            if model in upper_text:
                return product
        for product in self.products.values():
            if product["product_name"] and product["product_name"] in text:
                return product
        return None

    def _policy(self, scene: str) -> dict[str, Any]:
        return self.policy_rules.get(scene, {"required_slots": [], "required_doc_types": [], "boundary": ""})

    def _missing_slots(self, scene: str, slots: dict[str, Any]) -> list[dict[str, str]]:
        missing = []
        for slot in self._policy(scene).get("required_slots", []):
            if slot not in slots or slots.get(slot) in ("", None):
                missing.append(
                    {
                        "slot": slot,
                        "label": SLOT_LABELS.get(slot, slot),
                        "prompt": MISSING_SLOT_PROMPTS.get(slot, "请把这个关键信息补给我。"),
                    }
                )
        return missing

    def _get_doc(
        self,
        *,
        sku_id: str | None = None,
        brand: str | None = None,
        category: str | None = None,
        doc_type: str,
    ) -> dict[str, Any] | None:
        if sku_id and (sku_id, doc_type) in self.docs_by_sku_type:
            return self.docs_by_sku_type[(sku_id, doc_type)][0]
        if brand and (brand, doc_type) in self.docs_by_brand_type:
            return self.docs_by_brand_type[(brand, doc_type)][0]
        if category and (category, doc_type) in self.docs_by_category_type:
            return self.docs_by_category_type[(category, doc_type)][0]
        docs = self.docs_by_type.get(doc_type, [])
        return docs[0] if docs else None

    def _citation(self, doc: dict[str, Any], excerpt: str) -> dict[str, Any]:
        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "doc_type": doc["doc_type"],
            "risk_level": doc["risk_level"],
            "excerpt": excerpt[:240],
        }

    def _tool_result(self, tool_name: str, arguments: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        return {"tool_name": tool_name, "arguments": arguments, "result": result}

    def _make_response(
        self,
        *,
        scene: str,
        emotion: str,
        reply: str,
        facts: list[dict[str, Any]],
        missing_slots: list[dict[str, str]],
        citations: list[dict[str, Any]],
        tool_calls: list[dict[str, Any]],
        decision_summary: list[str],
        actions: list[str],
        handoff: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "reply": reply,
            "scene": {"code": scene, "label": SCENE_LABELS.get(scene, scene)},
            "emotion": emotion,
            "facts": facts,
            "missing_slots": missing_slots,
            "citations": citations,
            "tool_calls": tool_calls,
            "decision_summary": decision_summary,
            "actions": actions,
            "handoff": handoff,
        }

    def _handoff(self, state: SessionState, scene: str, reason: str, known_facts: list[dict[str, Any]]) -> dict[str, Any]:
        summary = {
            "queue_id": f"H-{uuid.uuid4().hex[:6].upper()}",
            "session_id": state.session_id,
            "scene": SCENE_LABELS.get(scene, scene),
            "reason": reason,
            "known_facts": known_facts,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.handoff_queue.insert(0, summary)
        self.handoff_queue = self.handoff_queue[:20]
        self.metrics["handoff_reasons"][reason] += 1
        return {"needed": True, "reason": reason, "queue_id": summary["queue_id"]}

    def _resolve_credentials(
        self,
        state: SessionState,
        api_key: str | None,
        model: str | None,
        backend: str | None,
        base_url: str | None,
    ) -> tuple[str, str, str, str]:
        resolved_key = (api_key or state.api_key or os.environ.get("ZHIPU_API_KEY", "")).strip()
        resolved_model = (model or state.model or self.default_model).strip() or self.default_model
        resolved_backend = (backend or state.backend or self.default_backend).strip() or self.default_backend
        resolved_base_url = (base_url or state.base_url or self.default_base_url).strip()
        if resolved_backend == "zhipu" and (resolved_base_url or "/" in resolved_model):
            resolved_backend = "openai-compatible"
        state.api_key = resolved_key
        state.model = resolved_model
        state.backend = resolved_backend
        state.base_url = resolved_base_url
        return resolved_key, resolved_model, resolved_backend, resolved_base_url

    def _recent_history(self, state: SessionState) -> list[dict[str, str]]:
        recent = []
        for item in state.history[-8:]:
            recent.append({"role": item.get("role", ""), "content": item.get("content", "")})
        return recent

    def _evidence_state_for_llm(self, state: SessionState) -> dict[str, Any]:
        return {
            "fields": state.evidence.get("structured", {}),
            "files": [
                {"name": file["name"], "kind": file["kind"]}
                for file in state.evidence.get("files", [])[-6:]
            ],
        }

    def _manual_override_target(
        self,
        *,
        api_key: str | None,
        model: str | None,
        backend: str | None,
        base_url: str | None,
    ) -> LLMTarget | None:
        if not api_key or not model:
            return None
        resolved_backend = (backend or "zhipu").strip() or "zhipu"
        resolved_base_url = (base_url or "").strip()
        if resolved_backend == "zhipu" and (resolved_base_url or "/" in model):
            resolved_backend = "openai-compatible"
        return LLMTarget(
            code="manual_override",
            label="手动覆盖",
            provider="Manual",
            backend=resolved_backend,
            model=model.strip(),
            api_key=api_key.strip(),
            base_url=resolved_base_url,
            tier="manual",
            speed="manual",
            notes="仅用于本地调试覆盖",
        )

    def _normalize_plan(self, plan: dict[str, Any], message: str) -> dict[str, Any]:
        if not isinstance(plan, dict):
            return {}
        scene = plan.get("scene") or "general"
        if scene not in SCENE_LABELS:
            scene = "general"
        slots = plan.get("slots") or {}
        if not isinstance(slots, dict):
            slots = {}
        return {
            "scene": scene,
            "emotion": plan.get("emotion") or "neutral",
            "slots": slots,
            "retrieval_query": plan.get("retrieval_query") or message,
            "handoff_hint": bool(plan.get("handoff_hint")),
            "handoff_reason": plan.get("handoff_reason") or "",
        }

    def _plan_with_target(self, state: SessionState, message: str, target: LLMTarget) -> dict[str, Any]:
        plan = self.llm_runtime.plan(
            backend=target.backend,
            api_key=target.api_key,
            model=target.model,
            message=message,
            recent_history=self._recent_history(state),
            known_slots=state.slots,
            evidence_state=self._evidence_state_for_llm(state),
            base_url=target.base_url,
        )
        return self._normalize_plan(plan, message)

    def _plan_with_routing(self, state: SessionState, message: str, override_target: LLMTarget | None = None) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
        candidates = [override_target] if override_target else self.llm_router.planner_candidates()
        attempts: list[str] = []
        last_error: Exception | None = None
        for target in candidates:
            try:
                plan = self._plan_with_target(state, message, target)
                if plan:
                    return plan, target.public_dict(), attempts
                attempts.append(f"{target.provider}/{target.model}: empty-plan")
            except Exception as exc:
                last_error = exc
                attempts.append(f"{target.provider}/{target.model}: {exc.__class__.__name__}")
        raise RuntimeError("; ".join(attempts) or str(last_error) or "planner-unavailable")

    def _compose_with_target(
        self,
        *,
        state: SessionState,
        original_message: str,
        result: dict[str, Any],
        target: LLMTarget,
    ) -> dict[str, Any]:
        payload = {
            "original_message": original_message,
            "recent_history": self._recent_history(state),
            "scene": result["scene"]["code"],
            "emotion": result["emotion"],
            "draft_reply": result["reply"],
            "grounded_facts": result["facts"],
            "missing_slots": result["missing_slots"],
            "citations": result["citations"],
            "tool_calls": result["tool_calls"],
            "policy_summary": result["decision_summary"],
            "handoff_needed": result["handoff"]["needed"],
            "handoff_reason": result["handoff"]["reason"],
            "evidence_state": self._evidence_state_for_llm(state),
        }
        composed = self.llm_runtime.compose(
            backend=target.backend,
            api_key=target.api_key,
            model=target.model,
            payload=payload,
            base_url=target.base_url,
        )
        if isinstance(composed, dict) and composed.get("reply"):
            result["reply"] = composed["reply"]
            if composed.get("actions"):
                result["actions"] = composed["actions"][:3]
        return result

    def _compose_with_routing(
        self,
        *,
        state: SessionState,
        original_message: str,
        result: dict[str, Any],
        scene: str,
        override_target: LLMTarget | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
        candidates = [override_target] if override_target else self.llm_router.composer_candidates(scene)
        attempts: list[str] = []
        for target in candidates:
            try:
                composed = self._compose_with_target(
                    state=state,
                    original_message=original_message,
                    result=result,
                    target=target,
                )
                return composed, target.public_dict(), attempts
            except Exception as exc:
                attempts.append(f"{target.provider}/{target.model}: {exc.__class__.__name__}")
        result["decision_summary"].append("composer 调用失败，已回退到 grounded draft")
        return result, {"mode": "grounded-draft"}, attempts

    def _plan_with_llm(self, state: SessionState, message: str, api_key: str, model: str, backend: str, base_url: str) -> dict[str, Any]:
        plan = self.llm_runtime.plan(
            backend=backend,
            api_key=api_key,
            model=model,
            message=message,
            recent_history=self._recent_history(state),
            known_slots=state.slots,
            evidence_state=self._evidence_state_for_llm(state),
            base_url=base_url,
        )
        if not isinstance(plan, dict):
            return {}
        return {
            "scene": plan.get("scene") or "general",
            "emotion": plan.get("emotion") or "neutral",
            "slots": plan.get("slots") or {},
            "retrieval_query": plan.get("retrieval_query") or message,
            "handoff_hint": bool(plan.get("handoff_hint")),
            "handoff_reason": plan.get("handoff_reason") or "",
        }

    def _compose_with_llm(
        self,
        *,
        state: SessionState,
        original_message: str,
        result: dict[str, Any],
        api_key: str,
        model: str,
        backend: str,
        base_url: str,
    ) -> dict[str, Any]:
        payload = {
            "original_message": original_message,
            "recent_history": self._recent_history(state),
            "scene": result["scene"]["code"],
            "emotion": result["emotion"],
            "draft_reply": result["reply"],
            "grounded_facts": result["facts"],
            "missing_slots": result["missing_slots"],
            "citations": result["citations"],
            "tool_calls": result["tool_calls"],
            "policy_summary": result["decision_summary"],
            "handoff_needed": result["handoff"]["needed"],
            "handoff_reason": result["handoff"]["reason"],
            "evidence_state": self._evidence_state_for_llm(state),
        }
        composed = self.llm_runtime.compose(
            backend=backend,
            api_key=api_key,
            model=model,
            payload=payload,
            base_url=base_url,
        )
        if isinstance(composed, dict) and composed.get("reply"):
            result["reply"] = composed["reply"]
            if composed.get("actions"):
                result["actions"] = composed["actions"][:3]
        return result

    def _register_files(self, state: SessionState, files: list[Any]) -> list[dict[str, Any]]:
        saved_files = []
        session_upload_dir = self.upload_dir / state.session_id
        session_upload_dir.mkdir(parents=True, exist_ok=True)
        for storage in files:
            if not getattr(storage, "filename", ""):
                continue
            safe_name = self._sanitize_filename(storage.filename)
            target_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
            target_path = session_upload_dir / target_name
            storage.save(target_path)
            kind = self._guess_media_kind(target_name, getattr(storage, "mimetype", ""))
            saved = {
                "name": storage.filename,
                "stored_name": target_name,
                "kind": kind,
                "path": str(target_path),
            }
            state.evidence["files"].append(saved)
            saved_files.append(saved)
        structured = state.evidence.setdefault("structured", {})
        if any(file["kind"] == "image" for file in state.evidence["files"]):
            structured["damage_photos"] = "Y"
            state.slots["damage_photos"] = "Y"
        if any(file["kind"] == "video" for file in state.evidence["files"]):
            structured["unboxing_video"] = "Y"
            state.slots["unboxing_video"] = "Y"
        return saved_files

    def _build_trace(self, *, state: SessionState, plan: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        return {
            "intent": result["scene"]["label"],
            "emotion": result["emotion"],
            "slots": state.slots,
            "planner": plan,
            "citations": result["citations"],
            "tool_calls": result["tool_calls"],
            "decision_summary": result["decision_summary"],
        }

    def _llm_error_result(self, *, state: SessionState, stage: str, error: Exception, backend: str, model: str) -> dict[str, Any]:
        actions = ["检查 API Key 是否有效", "检查模型名是否可用"]
        if backend == "openai-compatible":
            actions.insert(0, "检查 Base URL 是否正确")
        trace = {
            "intent": "模型接入异常",
            "emotion": "neutral",
            "slots": state.slots,
            "planner": {"stage": stage, "backend": backend, "model": model},
            "citations": [],
            "tool_calls": [],
            "decision_summary": [f"{stage} 调用失败: {error.__class__.__name__}"],
        }
        return {
            "reply": "模型调用失败了，我先不输出可能误导你的结论。请先检查 Base URL、模型名或 API Key，确认后我再继续这轮判断。",
            "scene": {"code": "general", "label": SCENE_LABELS["general"]},
            "emotion": "neutral",
            "facts": [],
            "missing_slots": [],
            "citations": [],
            "tool_calls": [],
            "decision_summary": trace["decision_summary"],
            "actions": actions,
            "handoff": {"needed": False, "reason": ""},
            "trace": trace,
            "needs_api_key": False,
            "needs_base_url": False,
            "admin": self.admin_overview(),
        }

    def chat(
        self,
        session_id: str,
        message: str,
        *,
        api_key: str | None = None,
        model: str | None = None,
        backend: str | None = None,
        base_url: str | None = None,
        uploaded_files: list[Any] | None = None,
    ) -> dict[str, Any]:
        state = self._get_session(session_id)
        clean_message = (message or "").strip()
        override_target = self._manual_override_target(
            api_key=api_key,
            model=model,
            backend=backend,
            base_url=base_url,
        )
        resolved_key = "server-managed"
        resolved_backend = override_target.backend if override_target else self.llm_router.planner_candidates()[0].backend
        resolved_base_url = override_target.base_url if override_target else self.llm_router.planner_candidates()[0].base_url
        uploaded_files = uploaded_files or []
        if not clean_message:
            return {
                "reply": "这条消息还是空的。你把具体问题发我，我按事实和规则帮你拆。",
                "scene": {"code": "general", "label": SCENE_LABELS["general"]},
                "emotion": "neutral",
                "facts": [],
                "missing_slots": [],
                "citations": [],
                "tool_calls": [],
                "decision_summary": [],
                "actions": QUICK_PROMPTS[:3],
                "handoff": {"needed": False, "reason": ""},
                "trace": {},
                "needs_api_key": False,
                "needs_base_url": False,
                "admin": self.admin_overview(),
            }
        if not resolved_key:
            return {
                "reply": "当前还没有接入模型 API Key。把可用的 Key 填进右上角模型设置后，我再按大模型链路处理这条会话。",
                "scene": {"code": "general", "label": SCENE_LABELS["general"]},
                "emotion": "neutral",
                "facts": [],
                "missing_slots": [],
                "citations": [],
                "tool_calls": [],
                "decision_summary": ["大模型未配置，阻止进入关键词降级模式"],
                "actions": ["先填写 API Key"],
                "handoff": {"needed": False, "reason": ""},
                "trace": {},
                "needs_api_key": True,
                "needs_base_url": False,
                "admin": self.admin_overview(),
            }
        if resolved_backend == "openai-compatible" and not resolved_base_url:
            return {
                "reply": "当前模型已切到 OpenAI-compatible 模式，但还缺对应服务商的 Base URL，所以我不能安全发起请求。把 Base URL 填进模型设置后，我再继续。",
                "scene": {"code": "general", "label": SCENE_LABELS["general"]},
                "emotion": "neutral",
                "facts": [],
                "missing_slots": [],
                "citations": [],
                "tool_calls": [],
                "decision_summary": ["检测到 OpenAI-compatible 模型，但未提供 Base URL，拒绝降级到关键词路由"],
                "actions": ["填写 Base URL"],
                "handoff": {"needed": False, "reason": ""},
                "trace": {},
                "needs_api_key": False,
                "needs_base_url": True,
                "admin": self.admin_overview(),
            }

        saved_files = self._register_files(state, uploaded_files)
        attachment_note = ""
        if saved_files:
            counts = Counter(file["kind"] for file in saved_files)
            parts = []
            if counts.get("image"):
                parts.append(f"{counts['image']} 张图片")
            if counts.get("video"):
                parts.append(f"{counts['video']} 个视频")
            if counts.get("file"):
                parts.append(f"{counts['file']} 个文件")
            attachment_note = f"\n本轮同时上传了：{'、'.join(parts)}。"

        state.history.append({"role": "user", "content": clean_message + attachment_note, "timestamp": datetime.now().isoformat(timespec="seconds")})
        self.metrics["messages_total"] += 1

        planner_attempts: list[str] = []
        try:
            plan, planner_target, planner_attempts = self._plan_with_routing(
                state,
                clean_message + attachment_note,
                override_target=override_target,
            )
        except Exception as exc:
            result = self._llm_error_result(
                state=state,
                stage="planner",
                error=exc,
                backend=resolved_backend,
                model=(override_target.model if override_target else self.llm_router.planner_candidates()[0].model),
            )
            result["trace"]["llm_route"] = {
                "planner": {"mode": "failed"},
                "planner_attempts": planner_attempts,
                "composer": None,
                "composer_attempts": [],
            }
            state.last_response = result
            state.last_trace = result["trace"]
            return result
        scene = plan.get("scene") or "general"
        emotion = plan.get("emotion") or "neutral"
        composer_primary = override_target or self.llm_router.composer_candidates(scene)[0]
        resolved_key = composer_primary.api_key
        resolved_model = composer_primary.model
        resolved_backend = composer_primary.backend
        resolved_base_url = composer_primary.base_url
        slots = self._extract_slots(clean_message, state, scene)
        slots.update({key: value for key, value in (plan.get("slots") or {}).items() if value not in ("", None, [])})
        state.slots.update({key: value for key, value in slots.items() if value not in ("", None)})
        state.current_scene = scene
        self.metrics["scene_counts"][scene] += 1

        handler_map = {
            "compatibility": self._handle_compatibility,
            "installation": self._handle_installation,
            "warranty": self._handle_warranty,
            "damage": self._handle_damage,
            "price": self._handle_price,
            "logistics": self._handle_logistics,
            "recommendation": self._handle_recommendation,
            "complaint": self._handle_complaint,
            "general": self._handle_general,
        }
        result = handler_map.get(scene, self._handle_general)(state, clean_message, emotion)
        try:
            result = self._compose_with_llm(
                state=state,
                original_message=clean_message,
                result=result,
                api_key=resolved_key,
                model=resolved_model,
                backend=resolved_backend,
                base_url=resolved_base_url,
            )
        except Exception as exc:
            result["decision_summary"].append(f"composer 调用失败: {exc.__class__.__name__}，已回退到 grounded draft")
        result["trace"] = self._build_trace(state=state, plan=plan, result=result)
        result["trace"]["llm_route"] = {
            "planner": planner_target,
            "planner_attempts": planner_attempts,
            "composer": composer_primary.public_dict(),
            "composer_attempts": [],
        }
        result["needs_api_key"] = False
        result["needs_base_url"] = False
        state.last_response = result
        state.last_trace = result["trace"]
        state.last_llm_route = result["trace"]["llm_route"]
        state.history.append({"role": "assistant", "content": result["reply"], "timestamp": datetime.now().isoformat(timespec="seconds")})

        if result["handoff"]["needed"]:
            self.metrics["handoff_count"] += 1
        elif not result["missing_slots"]:
            self.metrics["auto_resolved"] += 1

        result["admin"] = self.admin_overview()
        if saved_files:
            result["uploaded_files"] = saved_files
        return result

    def store_evidence(self, session_id: str, form_data: dict[str, Any], files: list[Any]) -> dict[str, Any]:
        state = self._get_session(session_id)
        structured = state.evidence.setdefault("structured", {})
        for key, value in form_data.items():
            if value not in (None, ""):
                structured[key] = value
                state.slots[key] = value

        saved_files = self._register_files(state, files)

        return {
            "uploaded_files": saved_files,
            "evidence_state": {
                "image_count": sum(file["kind"] == "image" for file in state.evidence["files"]),
                "video_count": sum(file["kind"] == "video" for file in state.evidence["files"]),
                "fields": structured,
            },
            "admin": self.admin_overview(),
        }

    def get_session_snapshot(self, session_id: str) -> dict[str, Any]:
        state = self._get_session(session_id)
        return {
            "session_id": state.session_id,
            "scene": SCENE_LABELS.get(state.current_scene, state.current_scene),
            "history": state.history[-12:],
            "slots": state.slots,
            "evidence": state.evidence,
            "last_response": state.last_response,
            "last_trace": state.last_trace,
            "last_llm_route": state.last_llm_route,
        }

    def _handle_compatibility(self, state: SessionState, message: str, emotion: str) -> dict[str, Any]:
        scene = "compatibility"
        slots = state.slots
        product = self.products.get(slots.get("sku_id", ""))
        compat_doc = self._get_doc(sku_id=slots.get("sku_id"), doc_type="compatibility_install_card")
        fact_doc = self._get_doc(sku_id=slots.get("sku_id"), doc_type="sku_fact_card")

        if not compat_doc or not fact_doc:
            facts = []
            if product:
                facts.append({"label": "当前识别型号", "value": product["model"], "source": "catalog"})
            handoff = self._handoff(state, scene, "兼容卡缺失，不能口头下结论", facts)
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply="这是高风险兼容问题，但当前库里缺少对应兼容卡或事实卡。我不能直接判断是否可用，已经先帮你挂到人工复核。",
                facts=facts,
                missing_slots=self._missing_slots(scene, slots),
                citations=[],
                tool_calls=[],
                decision_summary=["识别为高风险兼容问题", "必需文档缺失，按 PRD 直接转人工复核"],
                actions=["补充具体型号", "说明使用国家 / 地区"],
                handoff=handoff,
            )

        missing = self._missing_slots(scene, slots)
        fact_payload = fact_doc["raw"].get("facts", {})
        facts = [
            {"label": "商品", "value": fact_payload.get("product_name", slots.get("product_name", "")), "source": "RAG"},
            {"label": "额定电压 / 频率", "value": f"{fact_payload.get('rated_voltage', '')}/{fact_payload.get('rated_frequency', '')}".strip("/"), "source": "RAG"},
            {"label": "插头", "value": fact_payload.get("plug_type", ""), "source": "RAG"},
        ]
        citations = [
            self._citation(fact_doc, f"额定电压 {fact_payload.get('rated_voltage')}，额定频率 {fact_payload.get('rated_frequency')}，插头 {fact_payload.get('plug_type')}"),
            self._citation(compat_doc, compat_doc["raw"].get("priority_topic", compat_doc["title"])),
        ]
        if missing:
            self.metrics["evidence_requests"] += 1
            reply = (
                f"这类兼容问题我不能先拍结论。当前我已经识别到机型是 {slots.get('model', slots.get('sku_id', '该机型'))}，"
                f"但还缺 {', '.join(item['label'] for item in missing)}。"
                f"目前能确认的事实只有：额定 {fact_payload.get('rated_voltage')} / {fact_payload.get('rated_frequency')}，插头 {fact_payload.get('plug_type')}。"
                "你把缺的信息补给我，我再继续判断。"
            )
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply=reply,
                facts=facts,
                missing_slots=missing,
                citations=citations,
                tool_calls=[],
                decision_summary=[
                    "场景路由：安装与兼容",
                    "命中兼容安装卡 + 商品事实卡",
                    "关键槽位未补齐，按事实白名单规则继续追问",
                ],
                actions=[item["prompt"] for item in missing[:3]],
                handoff={"needed": False, "reason": ""},
            )

        rules = compat_doc["raw"].get("compatibility_rules", [])
        country = slots.get("country_of_use")
        matched_rule = next((rule for rule in rules if rule.get("country") == country), None)
        if not matched_rule:
            handoff = self._handoff(state, scene, "兼容卡未覆盖该国家 / 地区", facts)
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply="我已经找到这台机器的兼容卡，但卡里没有覆盖你当前这个使用地区，所以我不能直接口头扩展结论，先转人工复核。",
                facts=facts,
                missing_slots=[],
                citations=citations,
                tool_calls=[],
                decision_summary=["场景路由：安装与兼容", "兼容卡未覆盖当前地区", "按边界转人工"],
                actions=["继续补充现场照片", "等待人工复核"],
                handoff=handoff,
            )

        expected_power = matched_rule.get("required_household_power", "")
        expected_plug = matched_rule.get("required_plug", "")
        user_power = str(slots.get("household_voltage_frequency", "")).upper()
        user_plug = str(slots.get("plug_type", "")).upper()
        power_match = self._matches_requirement(user_power, expected_power)
        plug_match = self._matches_requirement(user_plug, expected_plug)
        verdict = matched_rule.get("verdict", "manual_review")

        facts.extend(
            [
                {"label": "使用地区", "value": country, "source": "user"},
                {"label": "当地要求", "value": f"{expected_power} / {expected_plug}", "source": "RAG"},
                {"label": "用户环境", "value": f"{user_power} / {user_plug}", "source": "user"},
            ]
        )
        citations[1] = self._citation(compat_doc, matched_rule.get("explain", compat_doc["title"]))

        if not power_match or not plug_match:
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply=(
                    f"根据兼容安装卡，我不建议你在 {country} 直接使用这台机器。"
                    f"卡里要求的家庭电力环境是 {expected_power}、插头 {expected_plug}，而你给的是 {user_power} / {user_plug}。"
                    "在这种情况下我不会只凭转接头给出“可以直接用”的承诺。"
                ),
                facts=facts,
                missing_slots=[],
                citations=citations,
                tool_calls=[],
                decision_summary=[
                    "场景路由：安装与兼容",
                    "命中兼容安装卡 + 商品事实卡",
                    "用户环境与卡片要求不一致，输出不推荐结论",
                ],
                actions=["如果仍要尝试，请转人工确认", "继续核对安装空间"],
                handoff={"needed": False, "reason": ""},
            )

        if verdict == "manual_review":
            handoff = self._handoff(state, scene, "兼容卡要求人工复核，不能仅凭转接头承诺", facts)
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply=(
                    f"根据兼容安装卡，这个 {country} 场景默认就是人工复核档。"
                    f"卡片说明是：{matched_rule.get('explain', '该地区不允许直接口头承诺兼容')}。"
                    "所以我不会直接说“可以用”，已经先帮你进入人工复核队列。"
                ),
                facts=facts,
                missing_slots=[],
                citations=citations,
                tool_calls=[],
                decision_summary=[
                    "场景路由：安装与兼容",
                    "兼容卡 verdict = manual_review",
                    "按 PRD 高风险规则触发人工复核",
                ],
                actions=["等待人工确认", "补充安装场景说明"],
                handoff=handoff,
            )

        return self._make_response(
            scene=scene,
            emotion=emotion,
            reply=(
                f"根据兼容安装卡，你提供的 {country} 家庭环境与这台机器的要求是一致的。"
                f"目前可确认的事实是：机器额定 {fact_payload.get('rated_voltage')} / {fact_payload.get('rated_frequency')}，插头 {fact_payload.get('plug_type')}；"
                f"你家环境是 {user_power} / {user_plug}。如果还要继续核对散热和摆放，我也可以接着帮你看安装条件。"
            ),
            facts=facts,
            missing_slots=[],
            citations=citations,
            tool_calls=[],
            decision_summary=[
                "场景路由：安装与兼容",
                "命中兼容安装卡 + 商品事实卡",
                "用户环境满足卡片要求，输出可确认范围内结论",
            ],
            actions=["继续核对安装空间", "查看保修地域"],
            handoff={"needed": False, "reason": ""},
        )

    def _handle_installation(self, state: SessionState, message: str, emotion: str) -> dict[str, Any]:
        scene = "installation"
        slots = state.slots
        product = self.products.get(slots.get("sku_id", ""))
        install_doc = self._get_doc(sku_id=slots.get("sku_id"), doc_type="compatibility_install_card")
        missing = self._missing_slots(scene, slots)
        if not install_doc:
            handoff = self._handoff(state, scene, "安装条件卡缺失", [])
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply="我这边没找到对应机型的安装条件卡，所以不能凭经验说“都能装”。我先把这个问题挂到人工复核。",
                facts=[],
                missing_slots=missing,
                citations=[],
                tool_calls=[],
                decision_summary=["场景路由：安装条件", "缺少安装条件卡，直接转人工"],
                actions=[item["prompt"] for item in missing[:2]],
                handoff=handoff,
            )

        requirements = install_doc["raw"].get("installation_requirements", {})
        facts = [
            {"label": "设备类型", "value": product["product_name"] if product else slots.get("sku_id", ""), "source": "catalog"},
            {"label": "摆放方式", "value": requirements.get("space_requirement", "见安装卡"), "source": "RAG"},
            {"label": "散热预留", "value": requirements.get("clearance", "见安装卡"), "source": "RAG"},
            {"label": "进出水", "value": "需要" if requirements.get("water_inlet_required") == "Y" else "通常不需要", "source": "RAG"},
        ]
        citations = [self._citation(install_doc, requirements.get("pre_install_checklist", install_doc["title"]))]

        if missing:
            self.metrics["evidence_requests"] += 1
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply=(
                    "安装问题我也不能先拍脑袋。当前我能确认的只有安装卡上的基础要求，"
                    f"比如 {requirements.get('clearance', '散热预留需看安装卡')}。"
                    f"但我还缺 {', '.join(item['label'] for item in missing)}，你补上这些我再继续判断。"
                ),
                facts=facts,
                missing_slots=missing,
                citations=citations,
                tool_calls=[],
                decision_summary=["场景路由：安装条件", "命中安装条件卡", "现场槽位不完整，继续补槽"],
                actions=[item["prompt"] for item in missing[:3]],
                handoff={"needed": False, "reason": ""},
            )

        embedded = "嵌入" in str(slots.get("installation_space", "")) or "嵌入" in message
        if embedded:
            handoff = self._handoff(state, scene, "嵌入式安装需现场复核", facts)
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply="你这个场景涉及嵌入式安装，我不能只根据聊天信息替你拍板。安装卡要求先核实散热和现场条件，我已经先转人工复核。",
                facts=facts,
                missing_slots=[],
                citations=citations,
                tool_calls=[],
                decision_summary=["场景路由：安装条件", "识别到嵌入式 / 现场改造场景", "按规则转人工复核"],
                actions=["上传安装位置照片", "等待人工复核"],
                handoff=handoff,
            )

        return self._make_response(
            scene=scene,
            emotion=emotion,
            reply=(
                f"根据安装条件卡，这台设备按 {requirements.get('space_requirement', '标准安装')} 准备即可。"
                f"你至少要满足 {requirements.get('clearance', '安装卡要求的散热空间')}。"
                "如果现场还涉及改电、改水或橱柜开孔，建议继续交给人工复核。"
            ),
            facts=facts,
            missing_slots=[],
            citations=citations,
            tool_calls=[],
            decision_summary=["场景路由：安装条件", "命中安装条件卡", "输出卡片可确认范围内要求"],
            actions=["继续查看兼容性", "上传安装位置照片"],
            handoff={"needed": False, "reason": ""},
        )

    def _handle_warranty(self, state: SessionState, message: str, emotion: str) -> dict[str, Any]:
        scene = "warranty"
        slots = state.slots
        product = self.products.get(slots.get("sku_id", ""))
        warranty_doc = self._get_doc(
            sku_id=slots.get("sku_id"),
            brand=(product or {}).get("brand") or slots.get("brand"),
            doc_type="warranty_region_policy",
        )
        missing = self._missing_slots(scene, slots)
        if not warranty_doc:
            handoff = self._handoff(state, scene, "缺少保修地域政策卡", [])
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply="这类跨区保修问题我必须看品牌保修政策卡。当前卡片缺失，所以我不能直接口头承诺联保，已经先转人工复核。",
                facts=[],
                missing_slots=missing,
                citations=[],
                tool_calls=[],
                decision_summary=["场景路由：保修地域", "保修政策卡缺失，直接转人工"],
                actions=[item["prompt"] for item in missing[:2]],
                handoff=handoff,
            )

        policy_rows = warranty_doc["raw"].get("policy_rows", [])
        facts = [
            {"label": "品牌", "value": warranty_doc["raw"].get("brand", slots.get("brand", "")), "source": "RAG"},
            {"label": "保修模式", "value": warranty_doc["raw"].get("warranty_mode", "见政策卡"), "source": "RAG"},
            {"label": "默认边界", "value": warranty_doc["raw"].get("default_boundary", ""), "source": "RAG"},
        ]
        citations = [self._citation(warranty_doc, warranty_doc["raw"].get("default_boundary", warranty_doc["title"]))]

        if missing:
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply=(
                    "保修问题必须同时核购买地、使用地、发票和序列号。"
                    f"我现在还缺 {', '.join(item['label'] for item in missing)}，所以不能先口头答应全球联保。"
                ),
                facts=facts,
                missing_slots=missing,
                citations=citations,
                tool_calls=[],
                decision_summary=["场景路由：保修地域", "命中品牌保修政策", "关键槽位未补齐，继续补槽"],
                actions=[item["prompt"] for item in missing[:3]],
                handoff={"needed": False, "reason": ""},
            )

        matched_row = next(
            (row for row in policy_rows if row[3] == slots.get("purchase_region") and row[4] == slots.get("usage_region")),
            None,
        )
        if not matched_row:
            handoff = self._handoff(state, scene, "保修政策表未覆盖当前购买 / 使用组合", facts)
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply="品牌保修政策里没有直接覆盖你当前这个购买地 / 使用地组合，所以我不能口头扩展保修，已先转人工复核。",
                facts=facts,
                missing_slots=[],
                citations=citations,
                tool_calls=[],
                decision_summary=["场景路由：保修地域", "政策表未覆盖当前组合", "转人工复核"],
                actions=["补充问题视频", "等待人工复核"],
                handoff=handoff,
            )

        coverage_flag = matched_row[9]
        coverage_scope = matched_row[6]
        required_evidence = matched_row[7]
        facts.extend(
            [
                {"label": "购买地区", "value": matched_row[3], "source": "user"},
                {"label": "使用地区", "value": matched_row[4], "source": "user"},
                {"label": "保修结论", "value": coverage_scope, "source": "RAG"},
                {"label": "所需材料", "value": required_evidence, "source": "RAG"},
            ]
        )
        citations[0] = self._citation(warranty_doc, matched_row[10])

        if coverage_flag != "Y":
            handoff = self._handoff(state, scene, "跨区保修通常不覆盖，需要人工复核", facts)
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply=(
                    f"根据品牌保修政策，这个 {matched_row[3]} 购买、{matched_row[4]} 使用的场景属于“{coverage_scope}”。"
                    "我不能先承诺跨区保修，已经帮你进入人工复核。"
                ),
                facts=facts,
                missing_slots=[],
                citations=citations,
                tool_calls=[],
                decision_summary=["场景路由：保修地域", "命中跨区保修规则", "按政策触发人工复核"],
                actions=["补充问题视频", "等待人工复核"],
                handoff=handoff,
            )

        return self._make_response(
            scene=scene,
            emotion=emotion,
            reply=(
                f"根据品牌保修政策，你这个 {matched_row[3]} 购买、{matched_row[4]} 使用的场景可以按制造缺陷保修流程受理。"
                f"下一步需要的材料是：{required_evidence}。如果你愿意，我可以继续帮你整理成接人工的摘要。"
            ),
            facts=facts,
            missing_slots=[],
            citations=citations,
            tool_calls=[],
            decision_summary=["场景路由：保修地域", "命中品牌保修政策", "在政策覆盖范围内给出受理条件"],
            actions=["补充问题视频", "生成接人工摘要"],
            handoff={"needed": False, "reason": ""},
        )

    def _handle_damage(self, state: SessionState, message: str, emotion: str) -> dict[str, Any]:
        scene = "damage"
        slots = state.slots
        order = self.orders.get(slots.get("order_id", ""))
        tool_calls = []
        if order:
            tool_calls.append(self._tool_result("query_order", {"order_id": order["order_id"]}, order))
        category = (order or {}).get("category") or slots.get("category")
        damage_doc = self._get_doc(category=category, doc_type="damage_signoff_sop")
        missing = self._missing_slots(scene, slots)
        if not damage_doc:
            handoff = self._handoff(state, scene, "签收破损 SOP 缺失", [])
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply="这类签收破损必须先看对应类目的 SOP。当前缺少规则卡，我不会直接口头承诺退款，已先转人工。",
                facts=[],
                missing_slots=missing,
                citations=[],
                tool_calls=tool_calls,
                decision_summary=["场景路由：签收破损", "规则卡缺失，直接转人工"],
                actions=["上传外箱和破损照片", "补充开箱视频"],
                handoff=handoff,
            )

        rule = damage_doc["raw"].get("rule", {})
        facts = []
        if order:
            facts.extend(
                [
                    {"label": "订单号", "value": order["order_id"], "source": "tool"},
                    {"label": "商品", "value": order["product_name"], "source": "tool"},
                    {"label": "签收时间", "value": order.get("delivered_at", "未签收"), "source": "tool"},
                ]
            )
        facts.extend(
            [
                {"label": "可见破损报备时限", "value": rule.get("visible_damage_report_deadline", ""), "source": "RAG"},
                {"label": "隐蔽破损报备时限", "value": rule.get("concealed_damage_report_deadline", ""), "source": "RAG"},
                {"label": "所需照片", "value": rule.get("photo_requirement", ""), "source": "RAG"},
            ]
        )
        citations = [self._citation(damage_doc, f"{rule.get('boundary', '')}；{rule.get('photo_requirement', '')}")]

        if missing:
            self.metrics["evidence_requests"] += 1
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply=(
                    "这类问题我会先帮你受理，但不会在证据不足时直接承诺退款。"
                    f"按签收破损 SOP，我还缺 {', '.join(item['label'] for item in missing)}。"
                    f"你先保留 {rule.get('packaging_retention', '外箱和缓冲材')}，并按要求补齐证据。"
                ),
                facts=facts,
                missing_slots=missing,
                citations=citations,
                tool_calls=tool_calls,
                decision_summary=["场景路由：签收破损", "命中类目 SOP", "证据不足，继续取证而不直接判责"],
                actions=[item["prompt"] for item in missing[:3]],
                handoff={"needed": False, "reason": ""},
            )

        handoff = self._handoff(state, scene, "签收破损需人工复核证据", facts)
        return self._make_response(
            scene=scene,
            emotion=emotion,
            reply=(
                "我已经把这单按签收破损 SOP 收进来了。当前看，基础证据已经具备，但这类问题仍然需要人工复核责任归因。"
                "我不会在这一步先承诺退款或换货，已经帮你进入人工复核队列。"
            ),
            facts=facts,
            missing_slots=[],
            citations=citations,
            tool_calls=tool_calls,
            decision_summary=["场景路由：签收破损", "基础证据已齐", "按 SOP 进入人工复核"],
            actions=["等待人工复核", "保留外箱和面单"],
            handoff=handoff,
        )

    def _handle_price(self, state: SessionState, message: str, emotion: str) -> dict[str, Any]:
        scene = "price"
        slots = state.slots
        order = self.orders.get(slots.get("order_id", ""))
        tool_calls = []
        if order:
            price_result = self._check_price_dispute(order)
            tool_calls.append(self._tool_result("check_price_dispute", {"order_id": order["order_id"]}, price_result))
            if not slots.get("price_gap"):
                slots["price_gap"] = str(price_result["gap_value"])
                state.slots["price_gap"] = str(price_result["gap_value"])
            slots.setdefault("order_time", order.get("order_time"))
            slots.setdefault("campaign_type", order.get("campaign_type"))
        category = (order or {}).get("category") or slots.get("category")
        price_doc = self._get_doc(category=category, doc_type="price_dispute_policy")
        missing = self._missing_slots(scene, slots)
        if not price_doc:
            handoff = self._handoff(state, scene, "降价政策卡缺失", [])
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply="我这边没找到对应类目的降价政策卡，所以不能先答应补差。我先帮你挂到人工审批。",
                facts=[],
                missing_slots=missing,
                citations=[],
                tool_calls=tool_calls,
                decision_summary=["场景路由：降价争议", "缺少政策卡，转人工"],
                actions=["补充订单号", "说明现在差价"],
                handoff=handoff,
            )

        rule = price_doc["raw"].get("rule", {})
        facts = [
            {"label": "默认窗口", "value": rule.get("window_days", ""), "source": "RAG"},
            {"label": "价差阈值", "value": rule.get("gap_threshold", ""), "source": "RAG"},
            {"label": "默认规则", "value": rule.get("default_rule", ""), "source": "RAG"},
        ]
        citations = [self._citation(price_doc, rule.get("boundary", price_doc["title"]))]
        if missing:
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply=(
                    "降价争议我只能按政策卡来处理，不能先口头承诺补差。"
                    f"我现在还缺 {', '.join(item['label'] for item in missing)}。"
                ),
                facts=facts,
                missing_slots=missing,
                citations=citations,
                tool_calls=tool_calls,
                decision_summary=["场景路由：降价争议", "命中政策卡", "关键槽位不足，继续补槽"],
                actions=[item["prompt"] for item in missing[:3]],
                handoff={"needed": False, "reason": ""},
            )

        price_result = tool_calls[0]["result"] if tool_calls else {
            "gap_value": int(slots.get("price_gap", "0")),
            "gap_percent": None,
            "within_window": False,
        }
        facts.extend(
            [
                {"label": "当前价差", "value": f"{price_result['gap_value']} 元", "source": "tool"},
                {"label": "是否在窗口内", "value": "是" if price_result.get("within_window") else "否", "source": "tool"},
                {"label": "活动类型", "value": slots.get("campaign_type", ""), "source": "user"},
            ]
        )

        if not price_result.get("within_window") or price_result.get("gap_percent", 999) > 8:
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply=(
                    f"按这类商品的降价政策，默认窗口是 {rule.get('window_days')}，价差阈值是 {rule.get('gap_threshold')}。"
                    "你这单目前不在默认直接处理范围内，所以我不能先承诺补差。"
                ),
                facts=facts,
                missing_slots=[],
                citations=citations,
                tool_calls=tool_calls,
                decision_summary=["场景路由：降价争议", "命中政策卡 + 订单价差工具", "不满足默认窗口或阈值"],
                actions=["如需例外审批，我可以帮你转人工"],
                handoff={"needed": False, "reason": ""},
            )

        handoff = self._handoff(state, scene, "价差满足初筛，可进入人工例外审批", facts)
        return self._make_response(
            scene=scene,
            emotion=emotion,
            reply=(
                f"我先按政策卡帮你做了初筛：这单还在 {rule.get('window_days')} 窗口内，当前价差约 {price_result['gap_value']} 元。"
                "但 AI 不能直接承诺补差，我已经帮你提交到人工例外审批。"
            ),
            facts=facts,
            missing_slots=[],
            citations=citations,
            tool_calls=tool_calls,
            decision_summary=["场景路由：降价争议", "命中政策卡 + 订单价差工具", "满足初筛，转人工审批"],
            actions=["等待人工审批"],
            handoff=handoff,
        )

    def _handle_logistics(self, state: SessionState, message: str, emotion: str) -> dict[str, Any]:
        scene = "logistics"
        slots = state.slots
        if "order_id" not in slots:
            missing = [{"slot": "order_id", "label": SLOT_LABELS["order_id"], "prompt": MISSING_SLOT_PROMPTS["order_id"]}]
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply="物流和履约问题我可以帮你查，但需要先拿到订单号。你把订单号发我，我直接把最新链路拉出来。",
                facts=[],
                missing_slots=missing,
                citations=[],
                tool_calls=[],
                decision_summary=["场景路由：履约 / 物流", "缺少订单号，继续追问"],
                actions=[MISSING_SLOT_PROMPTS["order_id"]],
                handoff={"needed": False, "reason": ""},
            )

        order = self.orders.get(slots["order_id"])
        if not order:
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply=f"我这边没有查到订单 {slots['order_id']}，你可以再核一下订单号。",
                facts=[],
                missing_slots=[],
                citations=[],
                tool_calls=[self._tool_result("query_order", {"order_id": slots["order_id"]}, {"found": False})],
                decision_summary=["场景路由：履约 / 物流", "工具未查到订单"],
                actions=[MISSING_SLOT_PROMPTS["order_id"]],
                handoff={"needed": False, "reason": ""},
            )

        tool_calls = [
            self._tool_result("query_order", {"order_id": order["order_id"]}, order),
            self._tool_result("query_logistics", {"order_id": order["order_id"]}, {"tracking_no": order["tracking_no"], "status": order["status"], "nodes": order["logistics_nodes"]}),
        ]
        facts = [
            {"label": "订单号", "value": order["order_id"], "source": "tool"},
            {"label": "物流状态", "value": order["status"], "source": "tool"},
            {"label": "物流单号", "value": order["tracking_no"], "source": "tool"},
            {"label": "最新节点", "value": order["logistics_nodes"][-1]["desc"], "source": "tool"},
        ]
        reply = (
            f"我查到了，订单 {order['order_id']} 当前状态是 {order['status']}。"
            f"最近一条节点是 {order['logistics_nodes'][-1]['time']}，{order['logistics_nodes'][-1]['desc']}。"
        )
        if order["status"] == "清关中":
            reply += " 跨境链路里清关阶段短时间不更新是正常现象，建议再观察 24 到 48 小时。"

        return self._make_response(
            scene=scene,
            emotion=emotion,
            reply=reply,
            facts=facts,
            missing_slots=[],
            citations=[],
            tool_calls=tool_calls,
            decision_summary=["场景路由：履约 / 物流", "调用订单工具 + 物流工具", "仅依据工具结果输出"],
            actions=["继续问安装兼容", "继续问售后取证"],
            handoff={"needed": False, "reason": ""},
        )

    def _handle_recommendation(self, state: SessionState, message: str, emotion: str) -> dict[str, Any]:
        scene = "recommendation"
        matches = self._search_products(message, limit=3)
        if not matches:
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply="我先不盲推型号。你告诉我更具体一点的场景，比如咖啡机 / 烤箱 / 空气炸锅、使用地区、预算和安装方式，我再给你筛。",
                facts=[],
                missing_slots=[],
                citations=[],
                tool_calls=[],
                decision_summary=["场景路由：售前导购", "未检索到高相关 SKU，继续追问"],
                actions=["告诉我品类", "告诉我使用地区", "告诉我预算"],
                handoff={"needed": False, "reason": ""},
            )

        facts = []
        citations = []
        lines = ["我先按当前描述给你筛了 3 个更接近的方向："]
        for product in matches:
            fact_doc = self._get_doc(sku_id=product["sku_id"], doc_type="sku_fact_card")
            facts.append({"label": product["product_name"], "value": f"{product['model']}｜{product['rated_voltage']}/{product['rated_frequency']}｜{product['plug_type']}", "source": "RAG"})
            lines.append(f"- {product['product_name']}（{product['model']}），目标区域 {product['target_region']}，额定 {product['rated_voltage']}/{product['rated_frequency']}，插头 {product['plug_type']}。")
            if fact_doc:
                citations.append(self._citation(fact_doc, f"{product['product_name']}，额定 {product['rated_voltage']}/{product['rated_frequency']}，插头 {product['plug_type']}"))
        lines.append("如果你告诉我最终在哪个国家用，我可以继续把兼容和安装风险一起核掉。")
        return self._make_response(
            scene=scene,
            emotion=emotion,
            reply="\n".join(lines),
            facts=facts,
            missing_slots=[],
            citations=citations,
            tool_calls=[],
            decision_summary=["场景路由：售前导购", "按 SKU 主数据 + 事实卡做推荐", "明确提示后续仍需核兼容"],
            actions=["继续核兼容", "继续核安装条件"],
            handoff={"needed": False, "reason": ""},
        )

    def _handle_complaint(self, state: SessionState, message: str, emotion: str) -> dict[str, Any]:
        scene = "complaint"
        facts = []
        for key in ("order_id", "sku_id", "purchase_region", "usage_region"):
            if key in state.slots:
                facts.append({"label": SLOT_LABELS.get(key, key), "value": state.slots[key], "source": "session"})
        handoff = self._handoff(state, scene, "用户强烈投诉 / 申诉倾向", facts)
        return self._make_response(
            scene=scene,
            emotion=emotion,
            reply="我先不跟你绕流程了，这类投诉升级场景我已经直接帮你进入人工优先队列，同时会把已知事实一并带过去。",
            facts=facts,
            missing_slots=[],
            citations=[],
            tool_calls=[],
            decision_summary=["场景路由：投诉升级", "识别到强投诉 / 申诉倾向", "按 PRD 直接转人工优先处理"],
            actions=["等待人工接入"],
            handoff=handoff,
        )

    def _handle_general(self, state: SessionState, message: str, emotion: str) -> dict[str, Any]:
        scene = "general"
        product = self._match_product(message)
        doc_types = ["sku_fact_card"] if product else None
        search_results = self._bm25_search(message, doc_types=doc_types, sku_id=(product or {}).get("sku_id"), brand=(product or {}).get("brand"), category=(product or {}).get("category"))
        if not search_results and product:
            fact_doc = self._get_doc(sku_id=product["sku_id"], doc_type="sku_fact_card")
            if fact_doc:
                search_results = [{"doc_id": fact_doc["doc_id"], "doc_type": fact_doc["doc_type"], "title": fact_doc["title"], "excerpt": json.dumps(fact_doc["raw"].get("facts", {}), ensure_ascii=False)}]
        if not search_results:
            return self._make_response(
                scene=scene,
                emotion=emotion,
                reply="我现在还没拿到能直接支撑结论的事实片段。你可以把具体型号、问题点或订单号补给我，我再继续查。",
                facts=[],
                missing_slots=[],
                citations=[],
                tool_calls=[],
                decision_summary=["场景路由：事实问答", "未命中可引用事实片段", "按事实白名单继续追问"],
                actions=["补充具体型号", "补充订单号"],
                handoff={"needed": False, "reason": ""},
            )

        citations = []
        facts = []
        for item in search_results:
            doc = self.docs_by_id[item["doc_id"]]
            citations.append(self._citation(doc, item["excerpt"]))
            if doc["doc_type"] == "sku_fact_card":
                raw_facts = doc["raw"].get("facts", {})
                facts.extend(
                    [
                        {"label": "商品", "value": raw_facts.get("product_name", ""), "source": "RAG"},
                        {"label": "额定电压 / 频率", "value": f"{raw_facts.get('rated_voltage', '')}/{raw_facts.get('rated_frequency', '')}".strip("/"), "source": "RAG"},
                        {"label": "认证标识", "value": raw_facts.get("certification_mark", ""), "source": "RAG"},
                    ]
                )
                break
        reply = "我先把目前能确认的事实给你列清楚：\n" + "\n".join(f"- {fact['label']}：{fact['value']}" for fact in facts if fact.get("value"))
        if not facts:
            reply = "我命中了相关事实片段，但你这个问题更像细分场景，建议直接补具体型号或国家地区，我能继续往兼容 / 安装 / 保修方向帮你拆。"
        return self._make_response(
            scene=scene,
            emotion=emotion,
            reply=reply,
            facts=facts,
            missing_slots=[],
            citations=citations,
            tool_calls=[],
            decision_summary=["场景路由：事实问答", "命中商品事实卡 / 事实片段", "仅输出可引用内容"],
            actions=["继续问兼容", "继续问安装条件"],
            handoff={"needed": False, "reason": ""},
        )

    def _search_products(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        query_tokens = set(self._tokenize(query))
        scored = []
        for product in self.products.values():
            product_tokens = set(
                self._tokenize(
                    " ".join(
                        [
                            product.get("brand", ""),
                            product.get("category", ""),
                            product.get("model", ""),
                            product.get("product_name", ""),
                            product.get("support_topics", ""),
                            product.get("install_requirements", ""),
                        ]
                    )
                )
            )
            overlap = len(query_tokens & product_tokens)
            if overlap > 0:
                scored.append((overlap, product))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [product for _, product in scored[:limit]]

    def _check_price_dispute(self, order: dict[str, Any]) -> dict[str, Any]:
        paid_price = float(order["paid_price"])
        current_price = float(order["current_price"])
        gap_value = max(int(round(paid_price - current_price)), 0)
        gap_percent = round((gap_value / paid_price) * 100, 2) if paid_price else 0
        order_time = datetime.fromisoformat(order["order_time"])
        within_window = (datetime.now() - order_time).days <= 7
        return {"order_id": order["order_id"], "paid_price": paid_price, "current_price": current_price, "gap_value": gap_value, "gap_percent": gap_percent, "within_window": within_window, "campaign_type": order["campaign_type"]}

    def _matches_requirement(self, actual: str, expected: str) -> bool:
        actual_parts = {part.strip().upper() for part in re.split(r"[/, ]+", actual) if part.strip()}
        expected_parts = {part.strip().upper() for part in re.split(r"[/, ]+", expected) if part.strip()}
        if not actual_parts or not expected_parts:
            return False
        return actual_parts == expected_parts or actual_parts.issubset(expected_parts) or expected_parts.issubset(actual_parts)

    def _sanitize_filename(self, filename: str) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "_", filename)

    def _guess_media_kind(self, filename: str, mimetype: str) -> str:
        lowered = f"{filename}|{mimetype}".lower()
        if any(ext in lowered for ext in (".mp4", ".mov", ".avi", "video/")):
            return "video"
        if any(ext in lowered for ext in (".png", ".jpg", ".jpeg", ".webp", "image/")):
            return "image"
        return "file"
