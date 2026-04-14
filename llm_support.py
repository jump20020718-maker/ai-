from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

from zhipuai import ZhipuAI


REQUEST_TIMEOUT_SECONDS = int(os.environ.get("AI_CS_LLM_TIMEOUT", "180"))


PLANNER_SYSTEM_PROMPT = """你是跨境进口家电 AI 客服系统的规划层。

你的任务不是直接回复用户，而是基于会话上下文输出严格 JSON，用于：
1. 识别当前场景 scene
2. 识别用户情绪 emotion
3. 从当前消息、会话上下文、已知槽位、附件状态里提取 slots
4. 生成 retrieval_query
5. 判断是否存在高风险转人工倾向 handoff_hint

要求：
- 只输出 JSON，不要解释
- scene 只能是 compatibility / installation / warranty / damage / price / logistics / recommendation / complaint / general
- emotion 只能是 neutral / anxious / angry / hesitant
- 如果用户使用“这个/那台/这单/它”等代词，要结合 recent_history 和 known_slots 解析
- 不要杜撰不存在的订单号、SKU 或保修结论
- 如果附件里有图片或视频，可在 slots 中标记 damage_photos / unboxing_video = "Y"
- 如果无法确认，slots 里就不要填
"""


COMPOSER_SYSTEM_PROMPT = """你是跨境进口家电 AI 客服前台回复层。

你只能基于提供给你的 grounded_facts、citations、tool_calls 和 policy_summary 来写回复。
规则：
- 不允许编造 facts 之外的信息
- 如果信息不足，就明确说明“暂时不能确认”并引导补充
- 如果 handoff_needed = true，就说明已转人工，不要假装已经判责
- 回复风格自然、克制、简洁，像高级客服，不要堆砌术语
- 不要输出 Markdown 标题
- 可适度引用附件状态，例如“我已经收到图片/视频”

只输出 JSON，格式：
{
  "reply": "...",
  "actions": ["...", "...", "..."]
}
"""


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text or ""
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


class ZhipuLLMRuntime:
    def __init__(self) -> None:
        self._clients: dict[str, ZhipuAI] = {}

    def _client(self, api_key: str) -> ZhipuAI:
        if api_key not in self._clients:
            self._clients[api_key] = ZhipuAI(api_key=api_key)
        return self._clients[api_key]

    def _zhipu_json_call(self, *, api_key: str, model: str, system_prompt: str, payload: dict[str, Any], temperature: float = 0.1, max_tokens: int = 1000) -> dict[str, Any]:
        response = self._client(api_key).chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content or "{}"
        return _extract_json_object(content)

    def _openai_compatible_json_call(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        system_prompt: str,
        payload: dict[str, Any],
        temperature: float = 0.1,
        max_tokens: int = 1000,
    ) -> dict[str, Any]:
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            url=base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            data = json.loads(response.read().decode("utf-8"))
        content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or "{}"
        return _extract_json_object(content)

    def _json_call(
        self,
        *,
        backend: str,
        api_key: str,
        model: str,
        system_prompt: str,
        payload: dict[str, Any],
        base_url: str = "",
        temperature: float = 0.1,
        max_tokens: int = 1000,
    ) -> dict[str, Any]:
        if backend == "openai-compatible":
            return self._openai_compatible_json_call(
                api_key=api_key,
                base_url=base_url,
                model=model,
                system_prompt=system_prompt,
                payload=payload,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        return self._zhipu_json_call(
            api_key=api_key,
            model=model,
            system_prompt=system_prompt,
            payload=payload,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def plan(
        self,
        *,
        backend: str,
        api_key: str,
        model: str,
        message: str,
        recent_history: list[dict[str, Any]],
        known_slots: dict[str, Any],
        evidence_state: dict[str, Any],
        base_url: str = "",
    ) -> dict[str, Any]:
        payload = {
            "message": message,
            "recent_history": recent_history,
            "known_slots": known_slots,
            "evidence_state": evidence_state,
        }
        return self._json_call(
            backend=backend,
            api_key=api_key,
            model=model,
            system_prompt=PLANNER_SYSTEM_PROMPT,
            payload=payload,
            base_url=base_url,
            temperature=0.05,
            max_tokens=900,
        )

    def compose(
        self,
        *,
        backend: str,
        api_key: str,
        model: str,
        payload: dict[str, Any],
        base_url: str = "",
    ) -> dict[str, Any]:
        return self._json_call(
            backend=backend,
            api_key=api_key,
            model=model,
            system_prompt=COMPOSER_SYSTEM_PROMPT,
            payload=payload,
            base_url=base_url,
            temperature=0.2,
            max_tokens=900,
        )
