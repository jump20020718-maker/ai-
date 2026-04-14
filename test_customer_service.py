from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from customer_service import CustomerServiceOrchestrator
from seed_loader import seed_database

PACKAGE_PATH = Path(r"C:\Users\JUMP\Downloads\ai_cs_rag_v2_package.zip")


class FakeLLMRuntime:
    def plan(self, *, backend, api_key, model, message, recent_history, known_slots, evidence_state, base_url=""):
        text = message or ""
        if "破损" in text or "外箱" in text:
            return {"scene": "damage", "emotion": "anxious", "slots": {}, "retrieval_query": text, "handoff_hint": False, "handoff_reason": ""}
        if "能在国外直接用吗" in text or "转接头" in text or "Type A/B" in text:
            slots = {}
            if "DELO-Bean-US-2027" in text:
                slots = {
                    "sku_id": "SKU-DELO-Bean-US",
                    "model": "DELO-Bean-US-2027",
                    "country_of_use": "US",
                    "household_voltage_frequency": "120V/60Hz",
                    "plug_type": "Type A/B",
                }
            elif "DELO-Caps-UK-2029" in text:
                slots = {"sku_id": "SKU-DELO-Caps-UK", "model": "DELO-Caps-UK-2029"}
            return {"scene": "compatibility", "emotion": "neutral", "slots": slots, "retrieval_query": text, "handoff_hint": False, "handoff_reason": ""}
        return {"scene": "general", "emotion": "neutral", "slots": {}, "retrieval_query": text, "handoff_hint": False, "handoff_reason": ""}

    def compose(self, *, backend, api_key, model, payload, base_url=""):
        return {"reply": payload["draft_reply"], "actions": payload.get("policy_summary", [])[:3]}


class BrokenLLMRuntime:
    def plan(self, *, backend, api_key, model, message, recent_history, known_slots, evidence_state, base_url=""):
        raise RuntimeError("boom")


@unittest.skipUnless(PACKAGE_PATH.exists(), "本地 RAG 数据包不存在，跳过集成测试")
class CustomerServiceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tempdir.name) / "ai_cs_test.db"
        seed_database(db_path=cls.db_path, package_path=PACKAGE_PATH, force=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def build_service(self) -> CustomerServiceOrchestrator:
        return CustomerServiceOrchestrator(db_path=self.db_path, llm_runtime=FakeLLMRuntime())

    def test_seed_loader_imports_expected_counts(self) -> None:
        service = self.build_service()
        self.assertEqual(service.data_summary["products"], 60)
        self.assertEqual(service.data_summary["knowledge_docs"], 220)
        self.assertEqual(service.data_summary["eval_cases"], 100)
        self.assertEqual(service.data_summary["field_specs"], 54)

    def test_compatibility_requires_slots_before_conclusion(self) -> None:
        service = self.build_service()
        result = service.chat("test-missing-slots", "DELO-Caps-UK-2029 能在国外直接用吗？", api_key="fake-key")
        missing_slots = {item["slot"] for item in result["missing_slots"]}
        self.assertEqual(result["scene"]["code"], "compatibility")
        self.assertIn("country_of_use", missing_slots)
        self.assertIn("household_voltage_frequency", missing_slots)
        self.assertIn("plug_type", missing_slots)
        self.assertIn("不能先拍结论", result["reply"])
        self.assertFalse(result["handoff"]["needed"])

    def test_compatibility_manual_review_triggers_handoff(self) -> None:
        service = self.build_service()
        result = service.chat(
            "test-manual-review",
            "De'Longhi这款全自动意式咖啡机（DELO-Bean-US-2027）在美国能直接用吗？家里是120V/60Hz，插座Type A/B。",
            api_key="fake-key",
        )
        self.assertEqual(result["scene"]["code"], "compatibility")
        self.assertTrue(result["handoff"]["needed"])
        self.assertGreaterEqual(len(result["citations"]), 2)
        self.assertIn("人工复核", result["reply"])

    def test_damage_claim_needs_evidence_before_resolution(self) -> None:
        service = self.build_service()
        result = service.chat("test-damage", "订单 ORD-240402 刚签收发现外箱破损，我应该怎么处理？", api_key="fake-key")
        missing_slots = {item["slot"] for item in result["missing_slots"]}
        self.assertEqual(result["scene"]["code"], "damage")
        self.assertIn("damage_photos", missing_slots)
        self.assertIn("unboxing_video", missing_slots)
        self.assertIn("不会在证据不足时直接承诺退款", result["reply"])
        self.assertFalse(result["handoff"]["needed"])


    def test_llm_failure_returns_safe_error_payload(self) -> None:
        service = CustomerServiceOrchestrator(db_path=self.db_path, llm_runtime=BrokenLLMRuntime())
        result = service.chat(
            "test-llm-error",
            "这台咖啡机能直接用吗",
            api_key="fake-key",
            model="Qwen/Qwen3.5-4B",
            backend="openai-compatible",
            base_url="https://example.invalid/v1",
        )
        self.assertEqual(result["scene"]["code"], "general")
        self.assertIn("模型调用失败", result["reply"])
        self.assertFalse(result["needs_api_key"])
        self.assertFalse(result["needs_base_url"])
        self.assertIn("planner 调用失败", result["decision_summary"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
