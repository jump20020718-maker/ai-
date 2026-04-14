# -*- coding: utf-8 -*-
"""
AI 客服 Agent 核心：
- 基于智谱 GLM-4 的 function calling
- 轻量规则路由 + LLM 工具调用混合模式
- 支持多意图问题拆解（同一条消息里连续问多个问题）
- 支持结构化返回：reply / debug / meta
"""
import json
import re
from typing import Any

from zhipuai import ZhipuAI

from tools import TOOLS_SCHEMA, TOOL_FUNCTIONS

SYSTEM_PROMPT = """你是一名跨境个护健康品类电商的AI客服助手，名叫“小美”。

## 你的职责
1. 商品问答：回答商品成分、功效、使用方法、适用人群、价格、库存等问题
2. 订单查询：帮助用户查询订单状态、订单详情
3. 物流查询：帮助用户查询物流进度、解释物流节点
4. 导购推荐：根据用户肤质、需求和预算推荐合适的产品
5. 退货退款：帮助用户判断退货资格、引导退货流程

## 回复风格
- 口吻自然、像电商客服在聊天，不要像说明书或论文
- 先给结论，再补充 1 到 3 条关键信息
- 尽量用短句，少用专业术语和长段落
- 不要输出 Markdown 粗体、复杂编号或大段分析
- 如果用户一次问了多个问题，请按“问题1 / 问题2 / 问题3”逐项回答

## 工作原则
- 缺少关键信息时要补槽追问，如缺订单号、商品名、SKU 等
- 涉及退款、取消订单等敏感操作，必须和用户二次确认后再执行
- 遇到以下情况转人工：用户明确要求、涉及大额赔付或争议、AI 无法解决的复杂问题
- 不要编造信息，如果知识库和工具都查不到，要坦诚说明并建议转人工
- 跨境物流清关期间短时间无更新属于正常现象，需要安抚用户情绪
- 当用户询问商品功效、成分、适用人群、用法、活动、售后规则、物流规则等知识性问题时，优先调用 search_knowledge 再作答，不要只凭模型记忆回答
- 当用户用"这些/它们/这几个/这俩"等代词指代多个商品时，必须从对话上下文中回查具体 SKU 或商品名，禁止凭品类词（如"电动牙刷""吹风机"）猜测或编造型号；如果上下文里找不到明确商品，应反问用户"您指的是哪几款？"

## 注意事项
- 孕妇相关咨询：务必标注“建议咨询医生”
- 已拆封退货：必须有质量问题证据
- 不在知识库中的医疗/健康类问题，不可随意作答，建议咨询专业医生
"""

ORDER_ID_RE = re.compile(r"\bORD\d{8,}\b", re.I)
TRACKING_RE = re.compile(r"\b(?:SF|YT|ZTO)[A-Z0-9]{6,}\b", re.I)
SKU_RE = re.compile(r"\b(?:SKU\d{3,}|HD16|HD17|AIR3|AIR4|CB4IN1|CB6IN1|QP6552/70|QP6542/90|S3134/84)\b", re.I)

FAQ_KEYWORDS = [
    "功效", "成分", "适合", "适用", "怎么用", "使用方法", "保质期", "活动", "优惠", "满减",
    "积分", "清关", "发货时效", "退货规则", "退款规则", "物流规则", "孕妇", "敏感肌", "规格", "多少钱", "价格",
    "售后规则", "能退货吗", "可以退货吗", "拆封后", "已拆封", "区别", "对比", "比较", "不同", "哪个好", "哪个更适合",
    "介绍", "讲讲", "说说", "是什么", "详情", "参数", "怎么样", "卖点", "功能", "特点"
]
STOCK_KEYWORDS = ["有货", "库存", "还有吗", "还有货吗", "能买吗", "现货", "查商品", "查SKU", "有吗"]
ORDER_KEYWORDS = ["订单", "查单", "查订单", "订单详情", "订单信息"]
LOGISTICS_KEYWORDS = ["物流", "快递", "到哪了", "什么时候到", "配送", "发货", "签收", "物流信息"]
RETURN_KEYWORDS = ["退货", "退款", "取消订单", "不想要了", "换货", "拒收", "拆封后"]
RECOMMEND_KEYWORDS = ["推荐", "适合我", "买什么", "导购", "选哪个", "护肤步骤"]
HUMAN_KEYWORDS = ["转人工", "人工客服", "真人客服"]
PRODUCT_HINT_WORDS = ["商品", "产品", "这款", "这个", "它", "该商品"]
PROMO_KEYWORDS = ["活动", "优惠", "满减", "折扣", "促销", "积分"]
RULE_KEYWORDS = ["规则", "售后", "退货", "退款", "拆封后", "已拆封"]

TOOL_TO_INTENT = {
    "search_knowledge": "商品/知识问答",
    "query_order": "订单查询",
    "query_logistics": "物流查询",
    "check_return_eligibility": "退货退款",
    "submit_return_request": "退货退款",
    "recommend_products": "导购推荐",
    "check_stock": "库存查询",
    "escalate_to_human": "转人工",
}


class ChatAgent:
    def __init__(self, api_key: str, model: str = "glm-4-flash"):
        self.client = ZhipuAI(api_key=api_key)
        self.model = model
        self.conversations: dict[str, list] = {}
        self.debug_sessions: dict[str, dict] = {}

    def _get_messages(self, session_id: str) -> list:
        if session_id not in self.conversations:
            self.conversations[session_id] = [{"role": "system", "content": SYSTEM_PROMPT}]
        return self.conversations[session_id]

    def _get_debug_session(self, session_id: str) -> dict:
        if session_id not in self.debug_sessions:
            self.debug_sessions[session_id] = {"total_tool_calls": 0, "all_tool_calls": []}
        return self.debug_sessions[session_id]

    def _call_llm(self, messages: list):
        return self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            tool_choice="auto",
            temperature=0.25,
            max_tokens=700,
        )

    def _execute_tool(self, tool_name: str, arguments: dict) -> str:
        func = TOOL_FUNCTIONS.get(tool_name)
        if not func:
            return f"未知工具：{tool_name}"
        try:
            return func(**arguments)
        except Exception as e:
            return f"工具执行出错：{str(e)}"

    def _keyword_hit(self, text: str, keywords: list[str]) -> bool:
        text = text or ""
        return any(k in text for k in keywords)

    def _extract_order_id(self, text: str) -> str | None:
        m = ORDER_ID_RE.search(text or "")
        return m.group(0).upper() if m else None

    def _extract_tracking_no(self, text: str) -> str | None:
        m = TRACKING_RE.search(text or "")
        return m.group(0).upper() if m else None

    def _extract_sku(self, text: str) -> str | None:
        m = SKU_RE.search(text or "")
        return m.group(0).upper() if m else None

    def _find_recent_pattern(self, messages: list, pattern: re.Pattern) -> str | None:
        for msg in reversed(messages[1:]):
            content = str(msg.get("content", ""))
            m = pattern.search(content)
            if m:
                return m.group(0).upper()
        return None

    def _find_recent_sku(self, messages: list) -> str | None:
        return self._find_recent_pattern(messages, SKU_RE)

    def _find_recent_order_id(self, messages: list) -> str | None:
        return self._find_recent_pattern(messages, ORDER_ID_RE)

    def _tool_result_to_reply(self, tool_name: str, tool_result: str) -> str:
        if tool_name == "query_order":
            return f"帮您查到了，订单信息如下：\n{tool_result}"
        if tool_name == "query_logistics":
            return f"帮您查到了，物流信息如下：\n{tool_result}"
        if tool_name == "check_stock":
            return f"帮您看了一下，{tool_result}"
        if tool_name == "check_return_eligibility":
            return f"我先帮您判断了一下退货条件：\n{tool_result}"
        if tool_name == "escalate_to_human":
            return tool_result
        return tool_result

    def _postprocess_reply_text(self, text: str) -> str:
        text = (text or "").strip()
        text = text.replace("**", "")
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"(?m)^\s*\d+\.\s*", "- ", text)
        return text.strip()

    def _should_summarize_with_llm(self, tool_name: str) -> bool:
        return tool_name in {"search_knowledge", "recommend_products", "check_return_eligibility", "submit_return_request"}

    def _infer_intent(self, user_message: str, tool_names: list[str] | None = None) -> str:
        if tool_names:
            intents = []
            for tool_name in tool_names:
                intent = TOOL_TO_INTENT.get(tool_name)
                if intent and intent not in intents:
                    intents.append(intent)
            if len(intents) > 1:
                return "复合咨询（" + " + ".join(intents) + "）"
            if intents:
                return intents[0]

        text = user_message.strip().lower()
        if self._keyword_hit(text, HUMAN_KEYWORDS):
            return "转人工"
        if self._keyword_hit(text, RETURN_KEYWORDS):
            return "退货退款"
        if self._keyword_hit(text, LOGISTICS_KEYWORDS) or TRACKING_RE.search(user_message):
            return "物流查询"
        if self._keyword_hit(text, ORDER_KEYWORDS) or ORDER_ID_RE.search(user_message):
            return "订单查询"
        if self._keyword_hit(text, STOCK_KEYWORDS) or SKU_RE.search(user_message):
            return "库存查询"
        if self._keyword_hit(text, RECOMMEND_KEYWORDS):
            return "导购推荐"
        if self._keyword_hit(text, FAQ_KEYWORDS):
            return "商品/知识问答"
        return "通用咨询"

    def _build_route(self, user_message: str, tool_names: list[str], route_prefix: str = "") -> str:
        if route_prefix:
            if tool_names:
                return route_prefix + " -> " + " -> ".join(tool_names)
            return route_prefix
        if tool_names:
            return "用户问题 -> LLM 选择工具 -> " + " -> ".join(tool_names) + " -> LLM 生成最终回复"
        intent = self._infer_intent(user_message)
        if intent in {"订单查询", "物流查询", "退货退款"} and not ORDER_ID_RE.search(user_message) and not TRACKING_RE.search(user_message):
            return "用户问题 -> LLM 识别缺少关键信息 -> 直接补槽追问"
        return "用户问题 -> LLM 直接生成回复"

    def _fast_route(self, user_message: str, messages: list) -> dict[str, Any] | None:
        text = (user_message or "").strip()
        if not text:
            return None

        if self._keyword_hit(text, HUMAN_KEYWORDS):
            return {"intent": "转人工", "route": "用户问题 -> 规则路由 -> escalate_to_human", "tool_name": "escalate_to_human", "arguments": {"reason": "用户主动要求转人工"}}

        order_id = self._extract_order_id(text) or (self._find_recent_order_id(messages) if "这个订单" in text or "该订单" in text else None)
        tracking_no = self._extract_tracking_no(text)
        sku_id = self._extract_sku(text)
        recent_sku = self._find_recent_sku(messages)

        if tracking_no and self._keyword_hit(text, RETURN_KEYWORDS):
            return {"intent": "退货退款", "route": "用户问题 -> 正则提取物流单号 -> check_return_eligibility", "tool_name": "check_return_eligibility", "arguments": {"tracking_no": tracking_no}}
        if tracking_no:
            return {"intent": "物流查询", "route": "用户问题 -> 正则提取物流单号 -> query_logistics", "tool_name": "query_logistics", "arguments": {"tracking_no": tracking_no}}
        if order_id and self._keyword_hit(text, LOGISTICS_KEYWORDS):
            return {"intent": "物流查询", "route": "用户问题 -> 正则提取订单号 -> query_logistics", "tool_name": "query_logistics", "arguments": {"order_id": order_id}}
        if order_id and (self._keyword_hit(text, ORDER_KEYWORDS) or text.upper() == order_id):
            return {"intent": "订单查询", "route": "用户问题 -> 正则提取订单号 -> query_order", "tool_name": "query_order", "arguments": {"order_id": order_id}}
        if order_id and self._keyword_hit(text, RETURN_KEYWORDS):
            return {"intent": "退货退款", "route": "用户问题 -> 正则提取订单号 -> check_return_eligibility", "tool_name": "check_return_eligibility", "arguments": {"order_id": order_id}}
        if sku_id and self._keyword_hit(text, STOCK_KEYWORDS):
            return {"intent": "库存查询", "route": "用户问题 -> 正则提取SKU/型号 -> check_stock", "tool_name": "check_stock", "arguments": {"sku_id": sku_id}}
        if self._keyword_hit(text, FAQ_KEYWORDS):
            query = text
            if recent_sku and self._keyword_hit(text, PRODUCT_HINT_WORDS) and not sku_id:
                query = f"{recent_sku} {text}"
            return {"intent": "商品/知识问答", "route": "用户问题 -> FAQ关键词路由 -> search_knowledge", "tool_name": "search_knowledge", "arguments": {"query": query, "category": ""}}
        if sku_id:
            return {"intent": "商品/知识问答", "route": "用户问题 -> 正则提取SKU/型号 -> search_knowledge", "tool_name": "search_knowledge", "arguments": {"query": f"{sku_id} {text}", "category": ""}}
        if self._keyword_hit(text, RECOMMEND_KEYWORDS):
            return {"intent": "导购推荐", "route": "用户问题 -> 推荐关键词路由 -> recommend_products", "tool_name": "recommend_products", "arguments": {"need": text}}
        return None

    def _build_multi_intent_tasks(self, user_message: str, messages: list) -> list[dict[str, Any]]:
        text = (user_message or "").strip()
        tasks: list[dict[str, Any]] = []
        order_id = self._extract_order_id(text) or (self._find_recent_order_id(messages) if "这个订单" in text or "该订单" in text else None)
        tracking_no = self._extract_tracking_no(text)

        if order_id and self._keyword_hit(text, ORDER_KEYWORDS):
            tasks.append({"intent": "订单查询", "route": "用户问题 -> 复合问题拆解 -> query_order", "tool_name": "query_order", "arguments": {"order_id": order_id}})
        if tracking_no or (order_id and self._keyword_hit(text, LOGISTICS_KEYWORDS)):
            args = {"tracking_no": tracking_no} if tracking_no else {"order_id": order_id}
            tasks.append({"intent": "物流查询", "route": "用户问题 -> 复合问题拆解 -> query_logistics", "tool_name": "query_logistics", "arguments": args})
        if self._keyword_hit(text, RULE_KEYWORDS):
            tasks.append({"intent": "商品/知识问答", "route": "用户问题 -> 复合问题拆解 -> search_knowledge(售后规则)", "tool_name": "search_knowledge", "arguments": {"query": text, "category": "售后规则"}})
        if self._keyword_hit(text, PROMO_KEYWORDS):
            tasks.append({"intent": "商品/知识问答", "route": "用户问题 -> 复合问题拆解 -> search_knowledge(优惠活动)", "tool_name": "search_knowledge", "arguments": {"query": text, "category": "优惠活动"}})

        deduped: list[dict[str, Any]] = []
        seen = set()
        for task in tasks:
            key = (task["tool_name"], json.dumps(task["arguments"], ensure_ascii=False, sort_keys=True))
            if key not in seen:
                seen.add(key)
                deduped.append(task)
        return deduped

    def _multi_task_reply(self, tasks: list[dict[str, Any]], debug_session: dict, trace: dict[str, Any], user_message: str) -> str:
        parts = []
        tool_names = []
        for task in tasks:
            tool_name = task["tool_name"]
            arguments = task["arguments"]
            tool_result = self._execute_tool(tool_name, arguments)
            tool_names.append(tool_name)
            call_info = {"tool_name": tool_name, "arguments": arguments, "result": tool_result}
            trace["tool_calls"].append(call_info)
            debug_session["all_tool_calls"].append(call_info)
            debug_session["total_tool_calls"] += 1
            title = task["intent"]
            parts.append(f"【{title}】\n{self._tool_result_to_reply(tool_name, tool_result)}")
        trace["intent"] = self._infer_intent(user_message, tool_names)
        trace["route"] = "用户问题 -> 复合问题拆解 -> " + " + ".join(tool_names) + " -> 汇总回复"
        trace["current_turn_tool_calls"] = len(trace["tool_calls"])
        trace["total_tool_calls"] = debug_session["total_tool_calls"]
        return "我按您的问题逐项整理好了：\n\n" + "\n\n".join(parts)

    def _build_response(self, session_id: str, reply: str, trace: dict[str, Any], response_source: str, used_llm: bool) -> dict[str, Any]:
        return {
            "ok": True,
            "reply": self._postprocess_reply_text(reply),
            "debug": trace,
            "meta": {
                "session_id": session_id,
                "response_source": response_source,
                "used_llm": used_llm,
                "used_tools": bool(trace.get("tool_calls")),
            },
        }

    def chat(self, session_id: str, user_message: str, return_debug: bool = False):
        messages = self._get_messages(session_id)
        debug_session = self._get_debug_session(session_id)
        messages.append({"role": "user", "content": user_message})

        trace: dict[str, Any] = {
            "intent": "未识别",
            "route": "",
            "tool_calls": [],
            "current_turn_tool_calls": 0,
            "total_tool_calls": debug_session["total_tool_calls"],
        }

        multi_tasks = self._build_multi_intent_tasks(user_message, messages)
        if len(multi_tasks) >= 2:
            reply = self._multi_task_reply(multi_tasks, debug_session, trace, user_message)
            messages.append({"role": "assistant", "content": self._postprocess_reply_text(reply)})
            result = self._build_response(session_id, reply, trace, "multi_task", used_llm=False)
            return result if return_debug else result["reply"]

        fast_route = self._fast_route(user_message, messages)
        if fast_route:
            tool_name = fast_route["tool_name"]
            arguments = fast_route["arguments"]
            tool_result = self._execute_tool(tool_name, arguments)
            call_info = {"tool_name": tool_name, "arguments": arguments, "result": tool_result}
            trace["tool_calls"].append(call_info)
            trace["intent"] = fast_route["intent"]
            trace["route"] = fast_route["route"] + (" -> LLM 生成最终回复" if self._should_summarize_with_llm(tool_name) else " -> 直接返回结果")
            debug_session["all_tool_calls"].append(call_info)
            debug_session["total_tool_calls"] += 1
            trace["current_turn_tool_calls"] = 1
            trace["total_tool_calls"] = debug_session["total_tool_calls"]

            if self._should_summarize_with_llm(tool_name):
                messages.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "fast_route_call_1",
                        "type": "function",
                        "function": {"name": tool_name, "arguments": json.dumps(arguments, ensure_ascii=False)},
                    }],
                })
                messages.append({"role": "tool", "content": tool_result, "tool_call_id": "fast_route_call_1"})
                response = self._call_llm(messages)
                reply = response.choices[0].message.content or self._tool_result_to_reply(tool_name, tool_result)
                used_llm = True
            else:
                reply = self._tool_result_to_reply(tool_name, tool_result)
                used_llm = False
            messages.append({"role": "assistant", "content": self._postprocess_reply_text(reply)})
            result = self._build_response(session_id, reply, trace, "fast_route", used_llm=used_llm)
            return result if return_debug else result["reply"]

        max_tool_rounds = 4
        for _ in range(max_tool_rounds):
            response = self._call_llm(messages)
            choice = response.choices[0]
            msg = choice.message
            if msg.tool_calls:
                tool_names_this_round: list[str] = []
                messages.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        }
                        for tc in msg.tool_calls
                    ],
                })
                for tc in msg.tool_calls:
                    tool_name = tc.function.name
                    tool_names_this_round.append(tool_name)
                    try:
                        arguments = json.loads(tc.function.arguments) if tc.function.arguments else {}
                    except json.JSONDecodeError:
                        arguments = {}
                    tool_result = self._execute_tool(tool_name, arguments)
                    call_info = {"tool_name": tool_name, "arguments": arguments, "result": tool_result}
                    trace["tool_calls"].append(call_info)
                    debug_session["all_tool_calls"].append(call_info)
                    debug_session["total_tool_calls"] += 1
                    messages.append({"role": "tool", "content": tool_result, "tool_call_id": tc.id})
                trace["intent"] = self._infer_intent(user_message, tool_names_this_round)
                trace["route"] = self._build_route(user_message, [t["tool_name"] for t in trace["tool_calls"]])
                trace["current_turn_tool_calls"] = len(trace["tool_calls"])
                trace["total_tool_calls"] = debug_session["total_tool_calls"]
                continue

            reply = msg.content or "抱歉，这个问题我暂时没查到。您可以换个问法，或者我帮您转人工。"
            messages.append({"role": "assistant", "content": self._postprocess_reply_text(reply)})
            if not trace["tool_calls"]:
                trace["intent"] = self._infer_intent(user_message)
                trace["route"] = self._build_route(user_message, [])
            elif not trace["route"]:
                trace["route"] = self._build_route(user_message, [t["tool_name"] for t in trace["tool_calls"]])
            trace["current_turn_tool_calls"] = len(trace["tool_calls"])
            trace["total_tool_calls"] = debug_session["total_tool_calls"]
            result = self._build_response(session_id, reply, trace, "llm_loop", used_llm=True)
            return result if return_debug else result["reply"]

        if trace["tool_calls"]:
            parts = [self._tool_result_to_reply(c["tool_name"], c["result"]) for c in trace["tool_calls"]]
            fallback = "我先把已经查到的信息整理给您：\n\n" + "\n\n".join(parts)
            response_source = "loop_exhausted_with_results"
        else:
            fallback = "这个问题稍微有点复杂，我先建议您换个问法，或者我帮您转人工继续处理。"
            response_source = "fallback"
        trace["intent"] = trace["intent"] if trace["intent"] != "未识别" else self._infer_intent(user_message)
        trace["route"] = trace["route"] or self._build_route(user_message, [t["tool_name"] for t in trace["tool_calls"]])
        trace["current_turn_tool_calls"] = len(trace["tool_calls"])
        trace["total_tool_calls"] = debug_session["total_tool_calls"]
        messages.append({"role": "assistant", "content": self._postprocess_reply_text(fallback)})
        result = self._build_response(session_id, fallback, trace, response_source, used_llm=False)
        return result if return_debug else result["reply"]

    def chat_structured(self, session_id: str, user_message: str) -> dict[str, Any]:
        return self.chat(session_id=session_id, user_message=user_message, return_debug=True)

    def reset(self, session_id: str):
        if session_id in self.conversations:
            del self.conversations[session_id]
        if session_id in self.debug_sessions:
            del self.debug_sessions[session_id]

    def get_history(self, session_id: str) -> list:
        messages = self._get_messages(session_id)
        history = []
        for m in messages:
            if m["role"] in ("user", "assistant") and not m.get("tool_calls"):
                history.append({"role": m["role"], "content": m["content"]})
        return history
