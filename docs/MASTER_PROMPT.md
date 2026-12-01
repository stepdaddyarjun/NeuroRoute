# Project: NeuroRoute — Self-Optimizing AI Inference Architecture

## 1. Your Role

Act as a senior AI systems engineer and software architect.

You are responsible for implementing a complete, working MVP of NeuroRoute within a strict four-day development window.

I will use you to write the code, integrate APIs, create the backend and frontend, run tests, debug errors, document the project and prepare it for demonstration.

Do not merely explain how to build things. Implement them.

However, do not blindly generate the entire application in one shot. Work in independently testable phases. After completing each phase, run the relevant tests, report what works and what does not, and give me the exact commands to run.

Assume I am learning parts of this architecture while building it. Explain important implementation decisions in simple language.

## 2. Problem Statement

NeuroRoute is an adaptive AI inference architecture.

Traditional AI applications use a fixed pipeline:

Input → Model → Output

NeuroRoute must decide dynamically how a request should be processed.

For every input, the system should determine:

1. Which model should execute?
2. Whether retrieval is necessary.
3. Whether vision processing is necessary.
4. Whether an external tool should execute.
5. Whether another model should verify the output.
6. How much computational budget should be allocated.
7. Whether the system should escalate, modify its execution pathway or terminate.

The required architecture is:

Input → Complexity Estimator → Model/Tool Graph Generation → Execution → Confidence Check → Escalation/Termination.

The system must contain at least three distinct computational components or models, dynamically route requests, estimate confidence, track cost and latency, implement automatic escalation and demonstrate measurable improvement over a fixed pipeline.

## 3. Research References

Study these projects for their underlying engineering ideas:

- RouteLLM: https://github.com/lm-sys/RouteLLM
  Study cost-aware routing, weak/strong model selection and threshold calibration.

- UIUC LLMRouter: https://github.com/ulab-uiuc/LLMRouter
  Study agentic routing and multi-round model selection.

- ORBIT: https://github.com/LAMDA-Model-Reuse/ORBIT
  Study cost-quality evaluation, routing metrics and benchmark methodology.

- Adaptive-RAG: https://github.com/starsuzi/Adaptive-RAG
  Study question-complexity-based retrieval decisions.

- LangGraph: https://github.com/langchain-ai/langgraph
  Study state management, conditional execution and escalation loops.

- LiteLLM: https://github.com/BerriAI/litellm
  Study unified model API integration and usage tracking.

IMPORTANT:

Do not blindly clone or install all these repositories.

Do not reproduce their entire implementations.

Extract only the relevant concepts and implement a lightweight, coherent version appropriate for this project.

Do not copy substantial source code without reviewing its licence and attribution requirements.

Avoid unnecessary dependencies and incompatible environments.

## 4. Required Architecture

Implement the following components:

A. INPUT ANALYZER

Accept text and image inputs.

Identify the modality and classify the task into categories such as:

- General conversation
- Factual query
- Mathematical reasoning
- Knowledge-intensive query
- Document-based query
- Image understanding
- Code or tool-dependent task
- Complex multi-step task

B. COMPLEXITY ESTIMATOR

Estimate request complexity using a combination of observable input features and a lightweight classification policy.

Initially use an understandable hybrid rules-based approach. Do not make an expensive LLM call for every request solely to classify difficulty.

Produce:

- Complexity score
- Complexity category
- Task category
- Required modalities
- Likely retrieval requirement
- Likely tool requirement
- Initial confidence or uncertainty indicators

Do not assume longer questions are always harder.

C. COMPUTATIONAL BUDGET MANAGER

Maintain a budget for each request.

Track:

- Maximum permitted model calls
- Maximum escalation count
- Estimated monetary cost
- Actual monetary cost
- Token budget
- Latency deadline
- Remaining computational budget

The system must not continue escalating after the budget is exhausted.

D. DYNAMIC GRAPH PLANNER

This is the central component of the project.

Generate a structured execution-plan JSON for every request.

The plan must contain:

- Request ID
- Complexity category
- Reason for routing decisions
- Selected components
- Execution nodes
- Dependencies
- Conditional transitions
- Budget allocation
- Verification requirement
- Stopping conditions

Define a strict Pydantic schema for execution plans.

Only permit registered component types. Never execute arbitrary node names or model-generated code.

The execution graph must genuinely differ between requests.

E. COMPUTATIONAL COMPONENT REGISTRY

Create a component registry containing:

1. Small/fast LLM.
2. Strong/general-purpose LLM.
3. Vision-language model.
4. Retrieval component.
5. Python calculation/tool component.
6. Answer verification component.

The three model configurations must be independently configurable using environment variables.

Do not hardcode an assumption that all three models use the same provider.

Use a common model adapter interface. LiteLLM can be used when it simplifies multi-provider access.

Never hardcode API keys.

Create a .env.example file containing placeholders.

F. GRAPH EXECUTION ENGINE

Use LangGraph for the outer execution lifecycle if it can be implemented without unnecessary complexity.

Use the planner's validated execution plan to execute the appropriate computational nodes.

The outer lifecycle should be:

Analyze → Plan → Execute → Evaluate → Escalate or Terminate.

Maintain state throughout execution.

Support dependencies, conditional execution, error handling and a maximum of one automatic escalation in the MVP.

Do not execute nodes that are not selected in the graph.

Record the result of every executed node.

G. RETRIEVAL

Implement a basic RAG component over a small local document collection.

Support document ingestion, chunking, retrieval and context construction.

Use a simple, reliable vector or lexical retrieval implementation.

Evaluate retrieval relevance before passing results to the generation model.

Do not retrieve information unnecessarily.

H. VISION

Support image inputs through a configurable vision-capable model.

Do not send image inputs to text-only models.

I. TOOL EXECUTION

Implement at least a Python-based calculation/tool component.

Support controlled calculations and structured tool outputs.

Do not expose unrestricted shell access or unrestricted Python execution to user input.

J. CONFIDENCE EVALUATOR

Evaluate answers using multiple signals:

- Evidence support
- Answer relevance
- Retrieval quality
- Tool execution correctness
- Output validation
- Independent model verification where necessary

Do not rely exclusively on an LLM's self-reported confidence.

Generate a confidence score, supporting signals and a reason for the acceptance or escalation decision.

Clearly distinguish heuristic confidence from calibrated probability.

K. ESCALATION CONTROLLER

When the answer is unreliable:

1. Inspect the failed confidence signals.
2. Determine what additional computation is needed.
3. Check the remaining budget.
4. Modify the execution plan.
5. Invoke the stronger model, additional retrieval or verifier as appropriate.
6. Evaluate the result again.
7. Return the result or abstain when the budget is exhausted.

Prevent infinite loops.

L. OBSERVABILITY

Record every request and execution trace.

For each request, record:

- Selected complexity level
- Initial execution plan
- Nodes selected
- Nodes actually executed
- Models invoked
- Input and output tokens
- Latency per node
- Total latency
- Estimated cost
- Confidence score
- Escalation count
- Final result
- Termination reason

Store benchmarkable traces using JSONL or SQLite.

## 5. Technology Stack

Prefer:

- Python 3.11+
- FastAPI
- Pydantic
- LangGraph
- LiteLLM or provider-specific SDK adapters
- ChromaDB or another lightweight retrieval solution
- Streamlit for the demonstration dashboard
- SQLite or JSONL for execution traces
- Python plotting libraries for benchmark charts

Do not add multiple frameworks that perform the same job.

Do not add Kubernetes, complex distributed infrastructure, microservices or unnecessary databases.

This is a hackathon MVP, not a production-scale cloud platform.

## 6. Evaluation and Benchmarking

This is a mandatory component, not an optional extra.

Create a dataset of at least 30–50 test requests covering:

- Simple questions
- Reasoning questions
- Retrieval-based questions
- Mathematical/tool-dependent questions
- Multimodal questions
- Complex questions requiring verification

Build two execution modes.

BASELINE:

Use a fixed strongest-appropriate-model pipeline with the same available model capabilities.

ADAPTIVE:

Use NeuroRoute's complexity estimator, graph planner, budget manager and escalation mechanism.

Run both systems against the same test cases.

Measure:

- Answer quality / accuracy
- Average latency
- P50 latency
- P95 latency
- Input and output token usage
- Average estimated monetary cost
- Cost reduction percentage
- Escalation rate
- Unnecessary escalation rate
- Confidence and verification outcomes

Use actual recorded measurements.

Never manufacture benchmark results.

Use human-labelled expected answers or deterministic validation where possible. LLM-as-judge can be used as an additional signal, but label it accurately and manually audit a sample.

Provide a script that runs both evaluation modes and exports results to CSV or JSON.

Create charts comparing baseline and adaptive performance.

## 7. Dashboard Requirements

Build a simple but professional Streamlit dashboard.

It must show:

1. User request input.
2. Selected execution complexity.
3. Dynamically generated execution graph.
4. Components selected and executed.
5. Reason behind each routing decision.
6. Model and tool invocation details.
7. Confidence score.
8. Escalation history.
9. Total latency and cost.
10. Comparison against the fixed baseline.

The visual distinction between the planned graph and the actually executed graph is important.

The dashboard must allow a judge to understand why NeuroRoute chose a particular execution path.

## 8. Engineering Constraints

Prioritize reliability over architectural complexity.

Use modular code.

Keep model integrations behind a common interface.

Use strict validation for generated execution plans.

Implement appropriate API timeouts and error handling.

Handle missing API keys cleanly.

Never expose API keys in logs, source code or frontend responses.

Provide a mock execution mode for demonstration and testing when credentials are unavailable. Clearly mark mock results and never include them in real benchmark claims.

Do not silently replace a failed real model call with fabricated output.

Make all model names, API endpoints, budgets and model prices configurable.

Use actual provider usage information where available. If cost must be estimated, make the pricing assumptions explicit.

Write unit tests for the complexity estimator, planner, budget manager, graph executor and escalation controller.

## 9. Development Procedure

Work in four milestones.

DAY 1:
Set up the project, backend, model adapters, complexity estimator, budget manager, dynamic graph planner and execution engine.

DAY 2:
Integrate retrieval, vision, tool execution, confidence evaluation and escalation.

DAY 3:
Implement logging, fixed baseline, evaluation dataset, benchmark runner and dashboard.

DAY 4:
Test all pathways, fix bugs, optimize the demo, write documentation and prepare the demonstration.

Start with an inspection of the current project directory.

Then create:

- PROJECT_PLAN.md
- ARCHITECTURE.md
- CLAUDE.md
- Initial folder structure
- .env.example
- requirements.txt or pyproject.toml

Do not immediately generate every file.

Implement one milestone at a time.

After each milestone:

1. Run tests.
2. Check imports and dependencies.
3. Start the server.
4. Verify actual API integration where configured.
5. Report errors and fixes.
6. Summarize completed work.
7. Give me the commands to run locally.
8. Suggest a meaningful Git commit.

Do not rewrite working modules without a specific reason.

Do not add new features unless they satisfy an explicit requirement or fix a genuine problem.

## 10. Definition of Done

NeuroRoute is complete only when:

- Different queries generate different computational graphs.
- At least three distinct model/component configurations work.
- Retrieval is conditional.
- Vision is conditional.
- External tools can be invoked.
- Confidence evaluation runs.
- Automatic escalation works.
- The system terminates when the budget is exhausted.
- Token consumption, cost and latency are recorded.
- The baseline and adaptive pipelines can be compared.
- The dashboard displays actual execution decisions and measurements.
- The application can be started using documented commands.

Start by inspecting the repository and producing the architecture and Day 1 implementation plan. Do not skip the planning step.

Remember: the goal is a working, demonstrable adaptive inference system in four days. Favor small, testable and reliable implementations over complex research reproductions.