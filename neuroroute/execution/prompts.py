"""Prompt templates for the model nodes. Kept short: shorter prompts = fewer tokens = cheaper and faster."""
from __future__ import annotations

ANSWER_SYSTEM = (
    "You are a helpful, accurate assistant. Answer the user's request directly and concisely. "
    "If you are not sure, say so instead of guessing."
)

ANSWER_WITH_CONTEXT_SYSTEM = (
    "You are a helpful, accurate assistant. Use the CONTEXT below to answer. If the context does not "
    "contain the answer, say so. Be concise.\n\nCONTEXT:\n{context}"
)

EXTRACT_EXPRESSION_SYSTEM = (
    "Convert the user's word problem into ONE arithmetic expression. Use only numbers, + - * / // % ** "
    "and parentheses, and the functions sqrt, log, exp, round, abs, min, max. "
    'Reply with JSON only, exactly like: {"expression": "3 * 4.5"}'
)

EXTRACT_CONTEXT_SUFFIX = (
    "\nTake any numbers the question refers to (prices, limits, counts) from this CONTEXT:\n{context}"
)

PHRASE_TOOL_RESULT_SYSTEM = (
    "A calculator computed the result for the user's question. Write ONE short sentence that answers "
    "the question using exactly this result: {result}"
)
