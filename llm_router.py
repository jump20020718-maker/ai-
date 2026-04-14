from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"


def _env_or_default(name: str, default: str) -> str:
    value = (os.environ.get(name) or "").strip()
    return value or default


@dataclass(frozen=True)
class LLMTarget:
    code: str
    label: str
    provider: str
    backend: str
    model: str
    api_key: str
    base_url: str = ""
    tier: str = "standard"
    speed: str = "balanced"
    notes: str = ""

    def public_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "label": self.label,
            "provider": self.provider,
            "backend": self.backend,
            "model": self.model,
            "tier": self.tier,
            "speed": self.speed,
            "notes": self.notes,
        }


class LLMRouter:
    def __init__(self) -> None:
        silicon_key = _env_or_default("AI_CS_SILICONFLOW_API_KEY", "sk-ylqxngatvchkpvbzoecuicbcraxbycuoejsbsbwohqfgpmwb")
        zhipu_key = _env_or_default("AI_CS_ZHIPU_API_KEY", "42863415b22941fd908ce4759a4ac81f.xXmxySQf26zsIch9")

        self.targets = {
            "silicon_qwen_light": LLMTarget(
                code="silicon_qwen_light",
                label="基础快答",
                provider="SiliconFlow",
                backend="openai-compatible",
                model="Qwen/Qwen2.5-7B-Instruct",
                api_key=silicon_key,
                base_url=SILICONFLOW_BASE_URL,
                tier="free",
                speed="fast",
                notes="适合基础知识问答、物流进度、导购首轮与轻量 FAQ。",
            ),
            "silicon_glm_policy": LLMTarget(
                code="silicon_glm_policy",
                label="复杂售后",
                provider="SiliconFlow",
                backend="openai-compatible",
                model="zai-org/GLM-4.6",
                api_key=silicon_key,
                base_url=SILICONFLOW_BASE_URL,
                tier="free",
                speed="smart",
                notes="适合兼容、安装、保修、破损、价差争议、投诉与规划类问题。",
            ),
            "zhipu_flash_light": LLMTarget(
                code="zhipu_flash_light",
                label="轻量兜底",
                provider="Zhipu",
                backend="zhipu",
                model="glm-4-flash-250414",
                api_key=zhipu_key,
                tier="free",
                speed="fast",
                notes="当 SiliconFlow 快速模型异常时兜底基础问答与结构化输出。",
            ),
            "zhipu_flash_smart": LLMTarget(
                code="zhipu_flash_smart",
                label="智能兜底",
                provider="Zhipu",
                backend="zhipu",
                model="glm-4.7-flash",
                api_key=zhipu_key,
                tier="free",
                speed="smart",
                notes="当复杂售后或规划链路需要兜底时承接高难度免费场景。",
            ),
        }

        self.scene_primary = {
            "general": self.targets["silicon_qwen_light"],
            "logistics": self.targets["silicon_qwen_light"],
            "recommendation": self.targets["silicon_qwen_light"],
            "compatibility": self.targets["silicon_glm_policy"],
            "installation": self.targets["silicon_glm_policy"],
            "warranty": self.targets["silicon_glm_policy"],
            "damage": self.targets["silicon_glm_policy"],
            "price": self.targets["silicon_glm_policy"],
            "complaint": self.targets["silicon_glm_policy"],
        }
        self.scene_fallback = {
            "general": self.targets["zhipu_flash_light"],
            "logistics": self.targets["zhipu_flash_light"],
            "recommendation": self.targets["zhipu_flash_light"],
            "compatibility": self.targets["zhipu_flash_smart"],
            "installation": self.targets["zhipu_flash_smart"],
            "warranty": self.targets["zhipu_flash_smart"],
            "damage": self.targets["zhipu_flash_smart"],
            "price": self.targets["zhipu_flash_smart"],
            "complaint": self.targets["zhipu_flash_smart"],
        }

    def planner_candidates(self) -> list[LLMTarget]:
        return [self.targets["silicon_glm_policy"], self.targets["zhipu_flash_smart"]]

    def composer_candidates(self, scene: str) -> list[LLMTarget]:
        scene_code = scene if scene in self.scene_primary else "general"
        return [self.scene_primary[scene_code], self.scene_fallback[scene_code]]

    def strategy_summary(self) -> dict[str, Any]:
        return {
            "mode": "server-managed",
            "headline": "服务端已接入免费模型策略",
            "summary": "基础咨询优先走 SiliconFlow 轻量模型，复杂售后与意图规划优先走 SiliconFlow 智能模型，异常时再切到智谱免费 Flash 兜底。",
            "buckets": [
                {
                    "name": "基础咨询",
                    "scenes": ["知识问答", "物流", "导购"],
                    "primary": self.targets["silicon_qwen_light"].public_dict(),
                    "fallback": self.targets["zhipu_flash_light"].public_dict(),
                },
                {
                    "name": "复杂售后",
                    "scenes": ["兼容", "安装", "保修", "破损", "价差", "投诉"],
                    "primary": self.targets["silicon_glm_policy"].public_dict(),
                    "fallback": self.targets["zhipu_flash_smart"].public_dict(),
                },
            ],
        }

    def route_snapshot(self) -> list[dict[str, Any]]:
        return [
            {
                "bucket": "基础咨询",
                "scenes": "知识问答 / 物流 / 导购",
                "primary": self.targets["silicon_qwen_light"].public_dict(),
                "fallback": self.targets["zhipu_flash_light"].public_dict(),
            },
            {
                "bucket": "复杂售后",
                "scenes": "兼容 / 安装 / 保修 / 破损 / 价差 / 投诉",
                "primary": self.targets["silicon_glm_policy"].public_dict(),
                "fallback": self.targets["zhipu_flash_smart"].public_dict(),
            },
            {
                "bucket": "意图规划",
                "scenes": "scene 识别 / 槽位补齐 / trace 规划",
                "primary": self.targets["silicon_glm_policy"].public_dict(),
                "fallback": self.targets["zhipu_flash_smart"].public_dict(),
            },
        ]

    def health_summary(self) -> dict[str, Any]:
        return {
            "mode": "server-managed",
            "free_only": True,
            "providers": [
                {
                    "provider": "SiliconFlow",
                    "status": "primary",
                    "models": 2,
                    "base_url": SILICONFLOW_BASE_URL,
                    "note": "OpenAI 兼容接口，承担主链路。",
                },
                {
                    "provider": "Zhipu",
                    "status": "fallback-ready",
                    "models": 2,
                    "base_url": "sdk-managed",
                    "note": "官方 SDK 兜底，承接主链路异常或免费模型切换。",
                },
            ],
        }


def build_llm_router() -> LLMRouter:
    return LLMRouter()
