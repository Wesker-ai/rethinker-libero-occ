"""Decode one explicit final answer; never search reasoning for fallback JSON."""

import re


def final_answer_text(raw):
    if not isinstance(raw, str):
        raise ValueError("text answer required")
    text = raw.strip()
    if "<answer>" in text or "</answer>" in text:
        if text.count("<answer>") != 1 or text.count("</answer>") != 1:
            raise ValueError("one closed final answer required")
        match = re.search(r"<answer>(.*?)</answer>", text, re.S)
        if match is None:
            raise ValueError("invalid final tags")
        text = match.group(1).strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n?```", text, re.S)
        if match is None:
            raise ValueError("incomplete final JSON fence")
        text = match.group(1).strip()
    return text
