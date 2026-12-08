"""All data shapes used by NeuroRoute (Pydantic v2, strict: unknown fields are rejected).

The most important one is ExecutionPlan: it is validated so that only registered node types,
known conditions, existing dependencies and acyclic graphs can ever reach the executor.
"""
from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- enums

class ModelRole(StrEnum):
    small = "small"
    medium = "medium"
    strong = "strong"
    vision = "vision"
    verifier = "verifier"
    audio = "audio"         # Session 2: speech-to-text (AUDIO_PROVIDER / AUDIO_MODEL); optional, not a chat model


# The chat-model roles (every request may need them). AUDIO is optional: only audio requests need it.
CHAT_ROLES = (ModelRole.small, ModelRole.medium, ModelRole.strong, ModelRole.vision, ModelRole.verifier)


class Modality(StrEnum):
    text = "text"
    image = "image"
    audio = "audio"


class TaskType(StrEnum):
    general_conversation = "general_conversation"
    factual_query = "factual_query"
    mathematical_reasoning = "mathematical_reasoning"
    knowledge_intensive = "knowledge_intensive"
    document_query = "document_query"
    image_understanding = "image_understanding"
    code_tool = "code_tool"
    complex_multi_step = "complex_multi_step"


class ComplexityCategory(StrEnum):
    trivial = "trivial"
    simple = "simple"
    moderate = "moderate"
    complex = "complex"
    high_risk = "high_risk"


class NodeType(StrEnum):
    """The ONLY node types that can appear in a plan (the component registry)."""
    retrieve = "retrieve"
    calculator = "calculator"
    vision = "vision"
    llm_small = "llm_small"
    llm_medium = "llm_medium"
    llm_strong = "llm_strong"
    verify = "verify"
    # Session 2: speech -> text. Always the FIRST node ("n0", no dependencies) of a plan for an audio request. It
    # runs in the analyze step (the estimator needs text), so the plan records it as already executed.
    transcribe = "transcribe"


TRANSCRIBE_NODE_ID = "n0"
LLM_NODE_TYPES = {NodeType.llm_small, NodeType.llm_medium, NodeType.llm_strong}


class Condition(StrEnum):
    always = "always"
    if_retrieval_relevant = "if_retrieval_relevant"
    if_retrieval_not_relevant = "if_retrieval_not_relevant"
    if_tool_succeeded = "if_tool_succeeded"
    if_tool_failed = "if_tool_failed"


# Conditions that mark a fallback branch (not on the "primary path" used for cost estimates).
FALLBACK_CONDITIONS = {Condition.if_retrieval_not_relevant, Condition.if_tool_failed}


class StoppingCondition(StrEnum):
    confidence_met = "confidence_met"
    max_escalations_reached = "max_escalations_reached"
    budget_exhausted = "budget_exhausted"
    deadline_exceeded = "deadline_exceeded"
    unrecoverable_error = "unrecoverable_error"


class Mode(StrEnum):
    adaptive = "adaptive"
    baseline_strong = "baseline_strong"
    baseline_medium = "baseline_medium"   # P8: same fixed pipeline with MEDIUM_LLM
    baseline_small = "baseline_small"
    # P10: benchmark mode only = adaptive WITH routing memory (online, per-run memory file). A trace of such a
    # request still says mode "adaptive"; its plan's `memory` field shows what memory did.
    adaptive_memory = "adaptive_memory"


class NodeStatus(StrEnum):
    executed = "executed"
    skipped = "skipped"
    failed = "failed"
    not_implemented = "not_implemented"   # stub component (arrives in a later phase)


class CallStatus(StrEnum):
    ok = "ok"
    error = "error"


class LLMTask(StrEnum):
    answer = "answer"
    extract_expression = "extract_expression"   # word problem -> {"expression": "..."}
    phrase_tool_result = "phrase_tool_result"   # tool result -> final sentence
    # P9 pathway repair: the documents were searched but were about another topic -> answer from general
    # knowledge (no context); Kestrel-specific facts must not be guessed.
    answer_general = "answer_general"


# ---------------------------------------------------------------- model calls

RETRIED_EMPTY_AFTER_REASONING = "empty_after_reasoning"


class EffortAttempt(Strict):
    """One request inside a reasoning-effort retry (bug fix after P12). A reasoning model (gpt-oss) can spend its
    whole max_tokens on hidden reasoning and return no answer text (finish_reason="length"); the adapter then asks
    once more at the next lower effort. Both requests are recorded here, so their tokens and cost stay visible."""
    reasoning_effort: str | None = None
    status: CallStatus
    empty: bool = False                 # the call worked but returned no answer text
    finish_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0               # estimated cost at reference prices (filled in by the executor)
    error: str | None = None
    # Reliability session: an attempt can also be one side of a provider FALLBACK (primary, then backup).
    provider: str | None = None         # None = the call's own provider
    model: str | None = None            # None = the call's own model (pricing is looked up by this id)
    requests: int = 1                   # billable model requests inside this attempt (an effort retry makes 2)
    error_type: str | None = None


class ErrorInfo(Strict):
    """A failure explained for people (reliability session). Built from neuroroute/core/errors.py."""
    type: str                           # an ErrorType value, e.g. "rate_limited"
    title: str                          # "The free AI service is busy."
    explanation: str                    # one plain sentence
    what_to_try: str
    retry_after_s: float | None = None  # seconds, when the provider told us
    detail: str = ""                    # the raw technical detail (redacted)


class Note(Strict):
    """Something the user should know about an answer that still worked (retried, backup model, cached, ...)."""
    type: str                           # a NoteType value, e.g. "fallback_used"
    text: str                           # plain words, shown as a small tag
    detail: str = ""


class LLMCallResult(Strict):
    """What every adapter call returns. On error, text is None: we never invent an answer."""
    role: ModelRole
    provider: str
    model: str
    status: CallStatus
    text: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0              # billed completion tokens (include hidden reasoning tokens)
    reasoning_tokens: int | None = None  # usage.completion_tokens_details.reasoning_tokens; None = not reported
    reasoning_effort: str | None = None  # what was sent (None = not sent)
    usage_reported: bool = False
    finish_reason: str | None = None   # from the API: "stop", "length", ...
    truncated: bool = False             # True when the answer hit max_tokens (finish_reason == "length")
    latency_ms: float = 0.0
    attempts: int = 1
    error: str | None = None
    mock: bool = False
    # Set only when the adapter retried at a lower reasoning effort. Token counts and latency above are then the
    # TOTAL of both requests; reasoning_effort is the effort of the last request; effort_attempts lists each one.
    retried_reason: str | None = None
    effort_attempts: list[EffortAttempt] = Field(default_factory=list)
    # Reliability session.
    error_type: str | None = None       # ErrorType of a failed call (rate_limited, timeout, invalid_key, ...)
    retry_after_s: float | None = None  # what the provider asked us to wait, when it said so
    # Provider fallback: the primary provider failed (429 / 5xx / timeout / connection) and the role's backup
    # answered (or failed too). Tokens and latency above are then the TOTAL of both sides; fallback_attempts lists
    # each side with its own provider, model, tokens and (filled in by the executor) cost. Never mock.
    fallback_from: str | None = None    # "groq:openai/gpt-oss-120b"
    fallback_to: str | None = None      # "gemini:gemini-3-flash-preview"
    fallback_reason: str | None = None  # the primary's error type, e.g. "rate_limited"
    fallback_attempts: list[EffortAttempt] = Field(default_factory=list)

    @property
    def requests(self) -> int:
        """Billable model requests this call made (effort retry = 2; fallback = both sides)."""
        if self.fallback_attempts:
            return sum(a.requests for a in self.fallback_attempts)
        return max(1, len(self.effort_attempts))


class TranscriptionResult(Strict):
    """What adapter.transcribe returns (Session 2). On error, text is None: we never invent a transcript."""
    role: ModelRole = ModelRole.audio
    provider: str
    model: str
    status: CallStatus
    text: str | None = None
    duration_s: float = 0.0      # end of the last segment (Groq's verbose_json has no documented top-level duration)
    billed_s: float = 0.0        # max(duration_s, minimum billed length) - what the provider charges for
    latency_ms: float = 0.0
    attempts: int = 1
    no_speech: bool = False      # empty text, or every segment has no_speech_prob > 0.6
    segments: int = 0
    error: str | None = None
    error_type: str | None = None
    retry_after_s: float | None = None
    mock: bool = False


class AudioNodeInfo(Strict):
    """The transcribe node's facts, kept in the trace. The audio itself is NEVER stored (only these numbers and the
    transcript text, which is redacted like everything else in a trace)."""
    audio_format: str
    audio_bytes: int = 0
    duration_s: float = 0.0
    billed_s: float = 0.0
    word_count: int = 0
    no_speech: bool = False
    transcript: str = ""


# ---------------------------------------------------------------- analysis / estimation

class InputAnalysis(Strict):
    text: str
    modalities: list[Modality]
    has_image: bool = False
    image_mime: str | None = None
    image_bytes: int = 0
    # The image itself: kept out of JSON output, traces and reprs.
    image_data_url: str | None = Field(default=None, exclude=True, repr=False)
    # Session 2: an audio request. text = typed text + transcript (the router works on that, exactly like text).
    has_audio: bool = False
    typed_text: str | None = None         # what the user typed (None when the request had no audio)
    transcript: str | None = None
    # The transcribe node's recorded result (it ran in the analyze step); the executor re-emits it as node n0.
    transcription: "NodeResult | None" = Field(default=None, exclude=True, repr=False)
    word_count: int
    sub_question_count: int
    markers: dict[str, list[str]] = Field(default_factory=dict)


class FeatureHit(Strict):
    name: str
    weight: float
    evidence: str
    # Final Prompt 3: character [start, end) of the words that fired this feature (filled by /plan/live only;
    # default [] so old traces still load).
    spans: list[tuple[int, int]] = Field(default_factory=list)


class ComplexityEstimate(Strict):
    score: float = Field(ge=0.0, le=1.0)
    category: ComplexityCategory
    task_type: TaskType
    modalities: list[Modality]
    needs_retrieval: bool
    needs_tool: bool
    needs_verification: bool
    retrieval_probe: float = Field(ge=0.0, le=1.0)
    features: list[FeatureHit]
    reasons: list[str]
    uncertainty_flags: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- plan

class RetrieveParams(Strict):
    top_k: int = Field(default=3, ge=1, le=20)


class CalculatorParams(Strict):
    """Exactly one source: `expression_from` (an extract_expression LLM node) or a literal `expression`
    (P9 fast path: the user typed a bare arithmetic expression, so no extraction call is needed)."""
    expression_from: str | None = None
    expression: str | None = Field(default=None, min_length=1, max_length=200)
    # P9 fast path: on success the calculator's own output is the answer ("<expression> = <result>"),
    # so no LLM phrasing call is needed.
    answer_template: bool | None = None

    @model_validator(mode="after")
    def _one_source(self) -> "CalculatorParams":
        if (self.expression_from is None) == (self.expression is None):
            raise ValueError("calculator needs exactly one of expression_from or expression")
        if self.answer_template and self.expression is None:
            raise ValueError("answer_template is only allowed with a literal expression (bare computation)")
        return self


class LLMParams(Strict):
    task: LLMTask = LLMTask.answer
    use_context_from: str | None = None
    tool_result_from: str | None = None
    max_tokens: int | None = Field(default=None, ge=1, le=4096)


class VisionParams(Strict):
    task: LLMTask = LLMTask.answer
    use_context_from: str | None = None
    max_tokens: int | None = Field(default=None, ge=1, le=4096)


class VerifyParams(Strict):
    evidence_from: str | None = None


class TranscribeParams(Strict):
    """What the transcription cost (it ran before planning). billed_s prices the node in the plan estimate."""
    billed_s: float = Field(default=0.0, ge=0, le=3600)
    audio_format: str | None = Field(default=None, max_length=8)


PARAMS_MODEL: dict[NodeType, type[Strict]] = {
    NodeType.retrieve: RetrieveParams,
    NodeType.calculator: CalculatorParams,
    NodeType.vision: VisionParams,
    NodeType.llm_small: LLMParams,
    NodeType.llm_medium: LLMParams,
    NodeType.llm_strong: LLMParams,
    NodeType.verify: VerifyParams,
    NodeType.transcribe: TranscribeParams,
}

# Param fields that refer to other node ids (they must be ancestors of the node).
NODE_REF_PARAMS = ("use_context_from", "tool_result_from", "expression_from", "evidence_from")


class PlanNode(Strict):
    id: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_]+$")
    type: NodeType
    depends_on: list[str] = Field(default_factory=list)
    condition: Condition = Condition.always
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_params(self) -> "PlanNode":
        try:
            parsed = PARAMS_MODEL[self.type].model_validate(self.params)
        except ValidationError as exc:
            raise ValueError(f"node {self.id!r}: invalid params for {self.type.value}: {exc.errors()}") from None
        self.params = parsed.model_dump(exclude_none=True)
        return self


class PlanComplexity(Strict):
    score: float = Field(ge=0.0, le=1.0)
    category: ComplexityCategory
    task_type: TaskType


class RoutingDecision(Strict):
    decision: str
    choice: str
    reason: str


class BudgetAllocation(Strict):
    preset: str
    max_model_calls: int = Field(gt=0)
    max_escalations: int = Field(ge=0, le=1)  # MVP: at most 1 escalation
    max_total_tokens: int = Field(gt=0)
    max_cost_usd: float = Field(gt=0)
    latency_deadline_ms: int = Field(gt=0)


class PlanEstimate(Strict):
    """Pre-run estimate for the primary path (fallback branches excluded), at reference prices."""
    model_calls: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    prices_known: bool = True


class MemoryNeighbour(Strict):
    """A similar past request found in routing memory, with the outcome NeuroRoute observed at runtime."""
    memory_id: str
    similarity: float = Field(ge=0.0, le=1.0)
    first_tier: str
    first_accepted: bool | None = None
    first_confidence: float | None = None
    escalated: bool = False
    escalation_kind: str | None = None     # tier_only | tier_plus_other | pathway_repair | other
    final_tier: str
    final_accepted: bool = False


class MemoryInfluence(Strict):
    """What routing memory looked at and changed for one plan (P10). Every lookup is recorded, also 'no change'."""
    store: str                              # mock | real | the per-run file name
    action: str = "none"                    # skip_ahead | step_down | none
    rule_tier: str | None = None            # tier from the rules, before memory
    memory_tier: str | None = None          # tier memory asked for (None = no change asked)
    planned_tier: str | None = None         # tier in the final plan (after the budget fit, which always wins)
    changed_plan: bool = False              # the plan differs from the plan without memory
    neighbours: list[MemoryNeighbour] = Field(default_factory=list)
    support_ids: list[str] = Field(default_factory=list)
    reason: str


class LearnedInfluence(Strict):
    """What the learned router (policy "learned", Final Prompt 2) saw and chose for one plan. p_t is a model
    estimate of P(correct | question, tier); c_t is the estimated cost at reference prices (USD)."""
    policy: str = "learned"
    model_id: str                           # data hash prefix of the router model file
    cost_penalty: float                     # lambda (per USD): LOW = willing to pay more
    lambda_source: str                      # "preset normal" | "request"
    applied: bool                           # False = a rule decided (image, bare arithmetic)
    rule_tier: str | None = None            # v1's tier for the answering step
    learned_tier: str | None = None         # argmax_t p_t - lambda * c_t
    guarded_tier: str | None = None         # after the guardrails (high_risk -> strong, code floor)
    planned_tier: str | None = None         # in the final plan (after the budget fit, which has the last word)
    p: dict[str, float] = Field(default_factory=dict)
    c: dict[str, float] = Field(default_factory=dict)
    neighbours: list[str] = Field(default_factory=list)          # ids of the (at most 5) nearest training questions
    neighbour_similarity: list[float] = Field(default_factory=list)
    cost_source: str = ""                   # knn | category | global
    reason: str


def topological_order(nodes: list[PlanNode]) -> list[str]:
    """Kahn's algorithm. Keeps the plan's listed order among ready nodes. Raises on cycles."""
    ids = [n.id for n in nodes]
    indegree = {n.id: len(set(n.depends_on)) for n in nodes}
    children: dict[str, list[str]] = {i: [] for i in ids}
    for n in nodes:
        for d in set(n.depends_on):
            children[d].append(n.id)
    order: list[str] = []
    ready = [i for i in ids if indegree[i] == 0]
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for c in children[cur]:
            indegree[c] -= 1
            if indegree[c] == 0:
                ready.append(c)
        ready.sort(key=ids.index)
    if len(order) != len(ids):
        stuck = sorted(set(ids) - set(order))
        raise ValueError(f"plan has a cycle involving nodes {stuck}")
    return order


def ancestors(nodes: list[PlanNode], node_id: str) -> set[str]:
    by_id = {n.id: n for n in nodes}
    seen: set[str] = set()
    stack = list(by_id[node_id].depends_on)
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(by_id[cur].depends_on)
    return seen


class ExecutionPlan(Strict):
    plan_id: str
    request_id: str
    amends_plan_id: str | None = None
    mode: Mode = Mode.adaptive
    complexity: PlanComplexity
    routing_decisions: list[RoutingDecision]
    nodes: list[PlanNode] = Field(min_length=1)
    answer_node: str
    budget: BudgetAllocation
    estimate: PlanEstimate
    verification_required: bool
    confidence_threshold: float = Field(ge=0.0, le=1.0)
    overrides: dict[str, str | float] = Field(default_factory=dict)
    stopping_conditions: list[StoppingCondition] = Field(min_length=1)
    memory: MemoryInfluence | None = None   # P10: None = memory was not consulted for this plan
    policy: str = "v1"                      # Final Prompt 2: v1 (rules) | learned
    learned: LearnedInfluence | None = None   # policy "learned" only

    @model_validator(mode="after")
    def _validate_graph(self) -> "ExecutionPlan":
        ids = [n.id for n in self.nodes]
        if len(ids) != len(set(ids)):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"duplicate node ids: {dupes}")
        id_set = set(ids)
        by_id = {n.id: n for n in self.nodes}
        for n in self.nodes:
            if n.id in n.depends_on:
                raise ValueError(f"node {n.id!r} depends on itself")
            missing = [d for d in n.depends_on if d not in id_set]
            if missing:
                raise ValueError(f"node {n.id!r} depends on missing nodes {missing}")
        topological_order(self.nodes)  # raises on cycles
        if self.answer_node not in id_set:
            raise ValueError(f"answer_node {self.answer_node!r} is not a node in the plan")

        for n in self.nodes:
            anc = ancestors(self.nodes, n.id)
            anc_types = {by_id[a].type for a in anc}
            if n.condition in (Condition.if_retrieval_relevant, Condition.if_retrieval_not_relevant) \
                    and NodeType.retrieve not in anc_types:
                raise ValueError(f"node {n.id!r}: condition {n.condition.value} needs a retrieve ancestor")
            if n.condition in (Condition.if_tool_succeeded, Condition.if_tool_failed) \
                    and NodeType.calculator not in anc_types:
                raise ValueError(f"node {n.id!r}: condition {n.condition.value} needs a calculator ancestor")
            for key in NODE_REF_PARAMS:
                ref = n.params.get(key)
                if ref is not None and ref not in anc:
                    raise ValueError(f"node {n.id!r}: params.{key}={ref!r} must be an ancestor node")
            if n.type == NodeType.calculator and n.params.get("expression_from") is not None:
                src = by_id[n.params["expression_from"]]
                if src.type not in LLM_NODE_TYPES or src.params.get("task") != LLMTask.extract_expression:
                    raise ValueError(f"node {n.id!r}: expression_from must be an llm node with task extract_expression")
            if n.params.get("use_context_from") is not None \
                    and by_id[n.params["use_context_from"]].type != NodeType.retrieve:
                raise ValueError(f"node {n.id!r}: use_context_from must point to a retrieve node")

        for i, n in enumerate(self.nodes):
            if n.type != NodeType.transcribe:
                continue
            if i != 0 or n.depends_on or n.condition != Condition.always:
                raise ValueError(f"node {n.id!r}: transcribe is allowed only as the first node, with no "
                                 "dependencies and condition always")

        has_verify = any(n.type == NodeType.verify for n in self.nodes)
        if has_verify != self.verification_required:
            raise ValueError("verification_required must be true exactly when the plan has a verify node")
        return self

    def node(self, node_id: str) -> PlanNode:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    def order(self) -> list[str]:
        return topological_order(self.nodes)


class TerminationReason(StrEnum):
    confidence_met = "confidence_met"
    max_escalations_reached = "max_escalations_reached"
    budget_exhausted = "budget_exhausted"
    deadline_exceeded = "deadline_exceeded"
    unrecoverable_error = "unrecoverable_error"
    baseline_complete = "baseline_complete"   # fixed pipelines have no confidence loop
    no_fix_available = "no_fix_available"     # low confidence, but no escalation step could change anything
    not_worth_escalating = "not_worth_escalating"   # Final Prompt 6 (policy learned+voc): VoC said a higher tier
                                                    # would not raise the chance of a right answer enough for its cost
    empty_transcript = "empty_transcript"     # Session 2: the recording had no speech; no model ran after it
    audio_too_long = "audio_too_long"         # Session 2: a non-WAV recording turned out longer than allowed


# ---------------------------------------------------------------- request

EMPTY_REQUEST_MESSAGE = "request needs text, an image, audio, or a combination"


class RouteRequest(Strict):
    """What a client sends to /plan, /route and /baseline. Images and audio are base64 (or a data URL) in JSON."""
    text: str = Field(default="", max_length=8000)
    image_b64: str | None = Field(default=None, repr=False)
    # Session 2: a recording (mp3, wav, m4a, ...). audio_format may be left out when audio_b64 is a data URL.
    audio_b64: str | None = Field(default=None, repr=False)
    audio_format: str | None = Field(default=None, max_length=16)
    budget_preset: str | None = None
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    request_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    use_memory: bool | None = None   # P10: None = settings memory.enabled; false = neither read nor write memory
    no_cache: bool = False           # reliability session: skip the API's answer cache ("Run fresh")
    # Final Prompt 2: lambda for policy "learned" (per USD; low = pay more for accuracy). Range checked against
    # config router.cost_penalty_min/max; ignored under policy v1 (recorded in overrides).
    # Final Prompt 3: "lambda" is accepted as another name for cost_penalty.
    cost_penalty: float | None = Field(default=None, ge=0.0, le=1e6,
                                       validation_alias=AliasChoices("cost_penalty", "lambda"))
    # Final Prompt 3 knobs: the effective budget is the SMALLER of the preset and the knob (a knob only tightens).
    max_cost_usd: float | None = Field(default=None, ge=0.0001, le=0.01)
    deadline_ms: int | None = Field(default=None, ge=1000, le=60000)

    @model_validator(mode="after")
    def _not_empty(self) -> "RouteRequest":
        if not self.text.strip() and not self.image_b64 and not self.audio_b64:
            raise ValueError(EMPTY_REQUEST_MESSAGE)
        return self


# ---------------------------------------------------------------- budget snapshot

class BudgetSnapshot(Strict):
    allocation: BudgetAllocation
    model_calls_used: int
    escalations_used: int
    input_tokens_used: int
    output_tokens_used: int
    estimated_cost_usd: float      # at reference prices
    billed_cost_usd: float         # 0 on free tiers
    elapsed_ms: float
    remaining_model_calls: int
    remaining_tokens: int
    remaining_cost_usd: float
    remaining_ms: float
    exhausted_reasons: list[str]


# NodeResult.error when the call itself succeeded but the model returned no answer text (e.g. a gpt-oss model spent
# its whole output-token budget on hidden reasoning). A real model outcome, not a provider error (P12).
EMPTY_ANSWER_ERROR = "model returned an empty answer"


class NodeResult(Strict):
    """Recorded by the executor (P2) for every node, including skipped ones."""
    node_id: str
    type: NodeType
    status: NodeStatus
    reason: str = ""
    output_summary: str = ""
    model: str | None = None
    model_label: str | None = None        # P8: model + effort for display, e.g. "gpt-oss-120b · high"
    reasoning_effort: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int | None = None   # None = the provider did not report it
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    truncated: bool = False   # the model hit its output-token limit (answer is cut off)
    error: str | None = None
    retried_reason: str | None = None     # "empty_after_reasoning" when the adapter retried at a lower effort
    effort_attempts: list[EffortAttempt] = Field(default_factory=list)   # both requests, each with tokens + cost
    error_type: str | None = None         # reliability session: ErrorType of a failed node
    retry_after_s: float | None = None
    fallback_from: str | None = None      # provider:model that failed (the backup then ran)
    fallback_to: str | None = None
    fallback_reason: str | None = None
    fallback_attempts: list[EffortAttempt] = Field(default_factory=list)  # both sides, each with tokens + cost
    audio: AudioNodeInfo | None = None    # Session 2: the transcribe node (length, billed seconds, transcript)


class EscalationRecord(Strict):
    """One escalation attempt: which signals failed, which fixes were chosen, and whether the budget allowed it."""
    failed_signals: list[str]
    action: str                                  # e.g. "llm_small -> llm_medium; retrieval top_k 3 -> 6"
    affordable: bool
    reason: str
    from_plan_id: str | None = None
    amended_plan_id: str | None = None
    fixes: list[str] = Field(default_factory=list)
    estimate: PlanEstimate | None = None         # pre-run estimate of the amended plan
    budget_problems: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- stop ledger (Final Prompt 3)

class StopRule(StrEnum):
    confident_enough = "confident_enough"
    verified = "verified"
    max_escalations_reached = "max_escalations_reached"
    budget_exhausted = "budget_exhausted"
    deadline_reached = "deadline_reached"
    no_better_option = "no_better_option"
    error = "error"
    fixed_pipeline = "fixed_pipeline"       # baselines: one fixed plan, no confidence check (approved addition)
    not_worth_it = "not_worth_it"           # Final Prompt 6: value of computation said stop (policy learned+voc)


class StopDecision(Strict):
    """Why the run stopped, in one plain sentence plus the numbers behind it. Computed from the existing
    termination logic after the fact; it never changes a decision."""
    rule: StopRule
    termination_reason: str
    sentence: str
    numbers: dict[str, float | int | str | None] = Field(default_factory=dict)


# ---------------------------------------------------------------- confidence (P4)

CONFIDENCE_LABEL = "heuristic confidence (not a calibrated probability)"


class VerifierVerdict(StrEnum):
    supported = "supported"
    unsupported = "unsupported"
    unsure = "unsure"


class SignalResult(Strict):
    """One confidence signal. Signals that don't apply are listed with applies=false and are not scored."""
    name: str
    applies: bool
    value: float | None = Field(default=None, ge=0.0, le=1.0)
    weight: float
    passed: bool | None = None          # None when the signal does not apply
    blocking: bool = False              # a failed blocking signal rejects the answer on its own
    detail: str = ""


LEARNED_CONFIDENCE_LABEL = "learned confidence, calibrated on dev"


class ConfidenceReason(Strict):
    """One piece of evidence and how much it moved the learned confidence (vs its training average)."""
    group: str
    label: str
    delta: float


class LearnedConfidence(Strict):
    """Final Prompt 6: P(correct | evidence) for this answer from the learned confidence model."""
    label: str = LEARNED_CONFIDENCE_LABEL
    model_id: str                         # data hash prefix of the confidence model file
    variant: str                          # "live": only evidence the running system has
    tier: str                             # small | medium | strong (the answering tier)
    probability: float = Field(ge=0.0, le=1.0)
    prior_p: float = Field(ge=0.0, le=1.0)   # the learned router's pre-answer p_t for this tier
    reasons: list[ConfidenceReason] = Field(default_factory=list)   # top 3 by size
    decides: bool = False                 # True only under policy learned+voc; otherwise information


class VoCCandidateRecord(Strict):
    tier: str
    p_right_if_right: float
    p_right_if_wrong: float
    p_u: float                            # chance the higher tier's answer is right
    gain: float                           # p_u - q
    cost: float                           # estimated USD at reference prices
    penalty: float                        # lambda * cost
    net: float                            # gain - penalty


class VoCRecord(Strict):
    """Final Prompt 6: the value-of-computation arithmetic after one answer."""
    from_tier: str
    q: float
    cost_penalty: float                   # lambda, per USD
    lambda_source: str
    choice: str | None = None             # tier to escalate to; None = stop
    escalate: bool = False
    sentence: str
    neighbours: int = 0
    candidates: list[VoCCandidateRecord] = Field(default_factory=list)
    decides: bool = False                 # True only under policy learned+voc (and VoC applies to this plan)


class ConfidenceReport(Strict):
    label: str = CONFIDENCE_LABEL
    plan_id: str
    score: float | None = Field(default=None, ge=0.0, le=1.0)   # None when there is no answer to score
    threshold: float
    accepted: bool
    signals: list[SignalResult]
    failed_signals: list[str]
    blocking_failures: list[str]
    reason: str
    learned: LearnedConfidence | None = None   # Final Prompt 6 (None: no model file, or not a text-tier answer)
    voc: VoCRecord | None = None               # Final Prompt 6 (None: VoC does not apply to this answer)


class AttemptRecord(Strict):
    """One execution of one plan (the original, or the amended plan after an escalation), with its FULL answer.
    The benchmark grades the pre-escalation answer too (unnecessary-escalation rate)."""
    plan_id: str
    answer: str | None = None
    confidence: float | None = None           # heuristic confidence, not a calibrated probability
    accepted: bool | None = None              # None for baseline modes (no confidence check)
    verifier_verdict: str | None = None       # supported / unsupported / unsure; None = no verifier or missing
    verifier_ran: bool = False


class Trace(Strict):
    """One JSON line per request in data/traces/YYYY-MM-DD.jsonl (MASTER_PROMPT 4L + plans, mode, mock)."""
    request_id: str
    timestamp: str                         # ISO 8601, UTC
    mode: Mode
    mock: bool
    input_text: str
    has_image: bool
    has_audio: bool = False                # Session 2: input_text then = typed text + transcript (see node n0)
    overrides: dict[str, str | float] = Field(default_factory=dict)
    complexity: ComplexityEstimate | None = None   # None for baseline modes
    initial_plan: ExecutionPlan | None = None
    amended_plan: ExecutionPlan | None = None
    nodes_selected: list[str] = Field(default_factory=list)
    nodes_executed: list[str] = Field(default_factory=list)
    node_results: list[NodeResult] = Field(default_factory=list)
    models_invoked: list[str] = Field(default_factory=list)       # model ids (pricing is looked up by id)
    roles_invoked: list[str] = Field(default_factory=list)        # P8: model + effort labels, e.g. "gpt-oss-120b · high"
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int | None = None    # sum over calls that reported it; None = no call reported it
    total_latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0        # at reference prices
    billed_cost_usd: float = 0.0           # 0 on free tiers
    confidence: float | None = None        # heuristic confidence, not a calibrated probability
    confidence_signals: dict[str, Any] = Field(default_factory=dict)
    escalation_count: int = Field(default=0, ge=0, le=1)
    escalations: list[EscalationRecord] = Field(default_factory=list)
    attempts: list[AttemptRecord] = Field(default_factory=list)   # one per executed plan, in order
    final_answer: str | None = None
    final_answer_plan_id: str | None = None   # which plan (original or amended) produced the final answer
    abstained: bool = False                   # no answer could be produced; final_answer is an abstain message
    low_confidence: bool = False
    termination_reason: TerminationReason
    budget: BudgetSnapshot | None = None
    error: str | None = None
    # Reliability session.
    error_info: ErrorInfo | None = None     # set when no answer was produced: plain title / explanation / what to try
    notes: list[Note] = Field(default_factory=list)   # retried, backup model, not verified, no documents, ...
    cached: bool = False                    # this request was answered from the API's answer cache (0 calls, $0)
    cached_from_request_id: str | None = None
    cached_age_s: float | None = None
    # Final Prompt 3.
    stop_decision: StopDecision | None = None
    view_token_sha256: str | None = None    # hash of the response's view_token (the token itself is never stored)


InputAnalysis.model_rebuild()
