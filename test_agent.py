# -*- coding: utf-8 -*-
"""
AI 客服 Agent 评估/测试脚本
- 支持加载结构化 case 文件
- 支持自动回归测试与 badcase 落盘
- 支持可选 LLM Judge 评估

示例：
python test_agent.py --api_key YOUR_KEY
python test_agent.py --api_key YOUR_KEY --judge-with-llm
python test_agent.py --api_key YOUR_KEY --regression-threshold 0.75
"""
import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from zhipuai import ZhipuAI

from agent import ChatAgent

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CASES_PATH = BASE_DIR / "eval_cases.json"
REPORT_DIR = BASE_DIR / "reports"


def load_cases(path: str | os.PathLike) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_intent(intent: str) -> str:
    return (intent or "").replace("复合咨询（", "").replace("）", "")


def evaluate_response(result: dict[str, Any], test_case: dict) -> dict:
    response = result.get("reply", "")
    debug = result.get("debug", {})
    keywords = test_case.get("expected_keywords", [])
    expected_tools = test_case.get("expected_tools", [])
    expected_intent = test_case.get("expected_intent", "")

    hits = [kw for kw in keywords if kw in response]
    miss = [kw for kw in keywords if kw not in response]
    keyword_recall = len(hits) / len(keywords) if keywords else 1.0

    actual_intent = debug.get("intent", "")
    intent_match = 1.0 if not expected_intent else float(expected_intent in actual_intent or _normalize_intent(expected_intent) in _normalize_intent(actual_intent))

    actual_tools = [t.get("tool_name", "") for t in debug.get("tool_calls", [])]
    if expected_tools:
        matched_tools = [t for t in expected_tools if t in actual_tools]
        tool_match = len(matched_tools) / len(expected_tools)
    else:
        matched_tools = []
        tool_match = 1.0

    score = round(keyword_recall * 0.5 + intent_match * 0.25 + tool_match * 0.25, 4)
    passed = score >= test_case.get("pass_threshold", 0.7)

    return {
        "keyword_hits": hits,
        "keyword_miss": miss,
        "keyword_recall": round(keyword_recall, 4),
        "intent_match": round(intent_match, 4),
        "tool_match": round(tool_match, 4),
        "matched_tools": matched_tools,
        "actual_intent": actual_intent,
        "actual_tools": actual_tools,
        "score": score,
        "pass": passed,
    }


def llm_judge(client: ZhipuAI, judge_model: str, test_case: dict, result: dict[str, Any]) -> dict[str, Any]:
    prompt = {
        "task": "评估 AI 客服回复质量",
        "instruction": "请仅返回 JSON，不要附加解释。字段: helpfulness(1-5), groundedness(1-5), tone(1-5), compliance(1-5), overall_pass(true/false), reason(字符串), badcase_tag(字符串)。",
        "case": test_case,
        "result": result,
    }
    resp = client.chat.completions.create(
        model=judge_model,
        messages=[
            {"role": "system", "content": "你是严格的 AI 客服评测员，只输出 JSON。"},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ],
        temperature=0.1,
        max_tokens=300,
    )
    content = resp.choices[0].message.content or "{}"
    start = content.find("{")
    end = content.rfind("}")
    if start >= 0 and end > start:
        content = content[start:end+1]
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {
            "helpfulness": None,
            "groundedness": None,
            "tone": None,
            "compliance": None,
            "overall_pass": False,
            "reason": f"LLM judge JSON 解析失败: {content}",
            "badcase_tag": "judge_parse_error",
        }


def ensure_report_dir() -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    return REPORT_DIR


def save_reports(output: dict[str, Any], badcases: list[dict[str, Any]]) -> dict[str, str]:
    report_dir = ensure_report_dir()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = report_dir / f"summary_{ts}.json"
    details_path = report_dir / f"details_{ts}.json"
    badcase_path = report_dir / f"badcases_{ts}.json"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(output["summary"], f, ensure_ascii=False, indent=2)
    with open(details_path, "w", encoding="utf-8") as f:
        json.dump(output["details"], f, ensure_ascii=False, indent=2)
    with open(badcase_path, "w", encoding="utf-8") as f:
        json.dump(badcases, f, ensure_ascii=False, indent=2)

    return {
        "summary": str(summary_path),
        "details": str(details_path),
        "badcases": str(badcase_path),
    }


def run_tests(
    api_key: str,
    model: str = "glm-4-flash",
    cases_path: str | os.PathLike = DEFAULT_CASES_PATH,
    sleep_seconds: float = 0.2,
    judge_with_llm: bool = False,
    judge_model: str = "glm-4-flash",
) -> dict[str, Any]:
    agent = ChatAgent(api_key=api_key, model=model)
    cases = load_cases(cases_path)
    results = []
    total_pass = 0
    badcases = []
    judge_client = ZhipuAI(api_key=api_key) if judge_with_llm else None

    print(f"\n{'='*70}")
    print(f"AI 客服 Agent 回归测试 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"模型: {model}")
    print(f"Case 数量: {len(cases)}")
    print(f"Case 文件: {cases_path}")
    print(f"{'='*70}\n")

    for i, tc in enumerate(cases, start=1):
        session_id = f"test_{tc['id']}"
        agent.reset(session_id)
        print(f"[{i}/{len(cases)}] {tc['id']} - {tc['scenario']}")

        turn_results = []
        last_result = None
        try:
            for msg in tc["messages"]:
                last_result = agent.chat(session_id, msg, return_debug=True)
                turn_results.append({"user": msg, "assistant": last_result})
                time.sleep(sleep_seconds)
        except Exception as e:
            last_result = {"reply": f"ERROR: {str(e)}", "debug": {}}
            turn_results.append({"error": str(e)})

        eval_result = evaluate_response(last_result or {"reply": "", "debug": {}}, tc)
        judge_result = None
        if judge_client and last_result:
            judge_result = llm_judge(judge_client, judge_model, tc, last_result)
            if judge_result.get("overall_pass") is False:
                eval_result["pass"] = False

        if eval_result["pass"]:
            total_pass += 1
        else:
            badcases.append({
                "id": tc["id"],
                "scenario": tc["scenario"],
                "messages": tc["messages"],
                "reply": (last_result or {}).get("reply", ""),
                "debug": (last_result or {}).get("debug", {}),
                "evaluation": eval_result,
                "judge": judge_result,
            })

        print(
            f"  {'PASS' if eval_result['pass'] else 'FAIL'} | "
            f"score={eval_result['score']:.2f} | "
            f"keywords={eval_result['keyword_recall']:.2f} | "
            f"intent={eval_result['intent_match']:.2f} | "
            f"tools={eval_result['tool_match']:.2f}"
        )

        results.append({
            "test_id": tc["id"],
            "category": tc["category"],
            "scenario": tc["scenario"],
            "messages": tc["messages"],
            "responses": turn_results,
            "evaluation": eval_result,
            "judge": judge_result,
        })

    total = len(cases)
    pass_rate = total_pass / total if total else 0
    summary = {
        "timestamp": datetime.now().isoformat(),
        "model": model,
        "cases_path": str(cases_path),
        "total_cases": total,
        "passed": total_pass,
        "failed": total - total_pass,
        "pass_rate": round(pass_rate, 4),
        "badcase_count": len(badcases),
        "metrics": {
            "score": round(sum(r["evaluation"]["score"] for r in results) / total, 4) if total else 0,
            "keyword_recall": round(sum(r["evaluation"]["keyword_recall"] for r in results) / total, 4) if total else 0,
            "intent_match": round(sum(r["evaluation"]["intent_match"] for r in results) / total, 4) if total else 0,
            "tool_match": round(sum(r["evaluation"]["tool_match"] for r in results) / total, 4) if total else 0,
        },
        "by_category": {},
    }

    for item in results:
        cat = item["category"]
        summary["by_category"].setdefault(cat, {"total": 0, "passed": 0})
        summary["by_category"][cat]["total"] += 1
        if item["evaluation"]["pass"]:
            summary["by_category"][cat]["passed"] += 1

    output = {"summary": summary, "details": results}
    paths = save_reports(output, badcases)
    print(f"\n总通过率: {pass_rate*100:.1f}% ({total_pass}/{total})")
    print(f"报告已保存: {paths}")
    return {**output, "report_paths": paths, "badcases": badcases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI客服Agent回归测试")
    parser.add_argument("--api_key", required=True, help="智谱API Key")
    parser.add_argument("--model", default="glm-4-flash", help="对话模型名称")
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH), help="case 文件路径")
    parser.add_argument("--judge-with-llm", action="store_true", help="是否启用 LLM 自动评估")
    parser.add_argument("--judge-model", default="glm-4-flash", help="Judge 模型名称")
    parser.add_argument("--sleep", type=float, default=0.2, help="每轮调用间隔秒数")
    parser.add_argument("--regression-threshold", type=float, default=0.7, help="最低通过率阈值，低于阈值进程返回非 0")
    args = parser.parse_args()

    result = run_tests(
        api_key=args.api_key,
        model=args.model,
        cases_path=args.cases,
        sleep_seconds=args.sleep,
        judge_with_llm=args.judge_with_llm,
        judge_model=args.judge_model,
    )
    if result["summary"]["pass_rate"] < args.regression_threshold:
        raise SystemExit(1)
