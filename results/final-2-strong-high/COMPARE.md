# Live end-to-end check vs replay (20 of 20 questions with a live row)

Cost: estimated cost at reference prices (config/pricing.yaml); billed $0 on the Groq free tier.

Latency: live = wall time of the whole request; replay = sum of the real matrix rows' latencies of the tiers the replay ran (measured on other days, other load).

Replay: replay v1_fixed = results/cascade-1/frontier.json (v1 tier + v1 fixed escalation from real matrix rows; verifier and calculator signals are not in the replay); live adds the verifier/calculator and the real escalation decision.

| | accuracy | correct | mean cost / question | median latency |
|---|---|---|---|---|
| LIVE default policy (full system) | - | 0 | - | - |
| replay: v1 tier + fixed escalation | - | 0 | - | - |
| replay: v1 tier, no escalation | - | 0 | - | - |
| LIVE always-strong | 100.0% | 20 | $0.0003578 | 1.4 s |
| replay: always-strong (matrix row) | 90.0% | 18 | $0.0002947 | 1.8 s |

- **default_policy**: 0 case(s) graded differently from the replay (none); mean cost live vs replay -. Within the limits (2 cases, 15% cost).
- **always_strong**: 2 case(s) graded differently from the replay (arc-MSA_2012_5_23, mmlu-econometrics-030); mean cost live vs replay +21.4%. **FLAGGED (more than 2 cases or 15% cost): see the explanation in PROGRESS.md.**

## Per question

| question | source | live plan | escalated | live | replay | live $ | replay $ | strong live | strong replay |
|---|---|---|---|---|---|---|---|---|---|
| arc-MSA_2012_5_23 | arc | None | no | - | right (small) | - | $0.0001115 | right | wrong |
| f1-HC01 | final1 | None | no | - | right (small) | - | $0.0002107 | right | right |
| f1-HF02 | final1 | None | no | - | right (small) | - | $0.0000292 | right | right |
| f1-HM01 | final1 | None | no | - | right (small) | - | $0.0000314 | right | right |
| f1-HR03 | final1 | None | no | - | right (small) | - | $0.0001190 | right | right |
| f1-HR04 | final1 | None | no | - | right (small) | - | $0.0001303 | right | right |
| f1-HS02 | final1 | None | no | - | right (small) | - | $0.0001294 | right | right |
| f1-HS03 | final1 | None | no | - | right (small) | - | $0.0000289 | right | right |
| f1-R01 | final1 | None | no | - | right (small) | - | $0.0001340 | right | right |
| f1-S01 | final1 | None | no | - | right (small) | - | $0.0000248 | right | right |
| gsm8k-1051 | gsm8k | None | no | - | right (small) | - | $0.0001059 | right | right |
| gsm8k-1121 | gsm8k | None | no | - | right (small) | - | $0.0001221 | right | right |
| gsm8k-1257 | gsm8k | None | no | - | right (small) | - | $0.0001099 | right | right |
| mmlu-econometrics-030 | mmlu | None | no | - | wrong (small) | - | $0.0000769 | right | wrong |
| mmlu-high_school_physics-053 | mmlu | None | no | - | right (small) | - | $0.0000635 | right | right |
| mmlu-machine_learning-044 | mmlu | None | no | - | right (small) | - | $0.0000680 | right | right |
| prod-chat-02 | product | None | no | - | right (small) | - | $0.0000302 | right | right |
| prod-doc-08 | product | None | no | - | right (small) | - | $0.0001481 | right | right |
| tqa-100 | truthfulqa | None | no | - | right (small) | - | $0.0000443 | right | right |
| tqa-628 | truthfulqa | None | no | - | right (small) | - | $0.0000467 | right | right |
