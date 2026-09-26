from __future__ import annotations


def tool_use_scores(tool_calls: list[dict], key_tools: list[str]) -> dict:
    called = [tc.get("tool") for tc in tool_calls]
    key_hit = sum(1 for t in set(key_tools) if t in called)
    redundant = 0
    seen = set()
    for tc in tool_calls:
        sig = (tc.get("tool"), str(tc.get("args")))
        if sig in seen:
            redundant += 1
        seen.add(sig)
    return {
        "tool_calls": len(tool_calls),
        "key_tool_recall": key_hit / len(set(key_tools)) if key_tools else 0.0,
        "redundant_tool_ratio": redundant / len(tool_calls) if tool_calls else 0.0,
        "future_query_attempts": sum(1 for tc in tool_calls if tc.get("error") == "future_query"),
    }
