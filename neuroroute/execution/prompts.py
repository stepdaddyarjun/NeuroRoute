"""Prompt templates for the model nodes. Kept short: shorter prompts = fewer tokens = cheaper and faster."""
from __future__ import annotations

ANSWER_SYSTEM = (
    "You are a helpful, accurate assistant. Answer the user's request directly and concisely. "
    "If you are not sure, say so instead of guessing."
)

# P9: the CONTEXT comes from the fictional Kestrel Robotics documents. A general question can still pull in a
# loosely related chunk (e.g. "policy", "warranty"); then the model should answer from general knowledge
# instead of refusing. Facts about Kestrel itself must come only from the context.
ANSWER_WITH_CONTEXT_SYSTEM = (
    "You are a helpful, accurate assistant. The CONTEXT below comes from the company documents of Kestrel "
    "Robotics. For facts about Kestrel Robotics (its products, policies, numbers, people), use ONLY the "
    "context; if the context does not contain the answer, say so. If the context is about a different topic "
    "than the question, answer from your general knowledge and add: \"(The company documents did not cover "
    "this.)\" Be concise.\n\nCONTEXT:\n{context}"
)

# P9 pathway repair ("drop context"): the documents were searched, were only weakly relevant, and the first
# answer said the context lacks the answer. The question is answered again WITHOUT the documents.
GENERAL_KNOWLEDGE_SYSTEM = (
    "You are a helpful, accurate assistant. The company documents of Kestrel Robotics were searched and did "
    "not cover this question, so answer from your general knowledge, directly and concisely. If the question "
    "asks for facts about Kestrel Robotics itself (its products, policies, numbers or people), do not guess: "
    "say that the company documents do not contain that information."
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
