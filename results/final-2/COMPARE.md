# Live end-to-end check vs replay (20 of 20 questions with both live rows ok)

Cost: estimated cost at reference prices (config/pricing.yaml); billed $0 on the Groq free tier.

Latency: live = wall time of the whole request; replay = sum of the real matrix rows' latencies of the tiers the replay ran (measured on other days, other load).

Replay: replay v1_fixed = results/cascade-1/frontier.json (v1 tier + v1 fixed escalation from real matrix rows; verifier and calculator signals are not in the replay); live adds the verifier/calculator and the real escalation decision.

| | accuracy | correct | mean cost / question | median latency |
|---|---|---|---|---|
| LIVE default policy (full system) | 95.0% | 19 | $0.0000968 | 0.9 s |
| replay: v1 tier + fixed escalation | 95.0% | 19 | $0.0000883 | 1.9 s |
| replay: v1 tier, no escalation | 95.0% | 19 | $0.0000883 | - |
| LIVE always-strong | 95.0% | 19 | $0.0001972 | 0.8 s |
| replay: always-strong (matrix row) | 90.0% | 18 | $0.0002947 | 1.8 s |

- **default_policy**: 0 case(s) graded differently from the replay (none); mean cost live vs replay +9.7%. Within the limits (2 cases, 15% cost).
- **always_strong**: 1 case(s) graded differently from the replay (arc-MSA_2012_5_23); mean cost live vs replay -33.1%. **FLAGGED (more than 2 cases or 15% cost): see the explanation in PROGRESS.md.**

## Per question

| question | source | live plan | escalated | live | replay | live $ | replay $ | strong live | strong replay |
|---|---|---|---|---|---|---|---|---|---|
| arc-MSA_2012_5_23 | arc | llm_small,calculator,llm_small,llm_medium | yes | right | right (small) | $0.0003854 | $0.0001115 | right | wrong |
| f1-HC01 | final1 | retrieve,llm_small,llm_medium | no | right | right (small) | $0.0001967 | $0.0002107 | right | right |
| f1-HF02 | final1 | llm_small | no | right | right (small) | $0.0000299 | $0.0000292 | right | right |
| f1-HM01 | final1 | calculator,llm_medium | no | right | right (small) | $0.0000000 | $0.0000314 | right | right |
| f1-HR03 | final1 | retrieve,llm_small,llm_medium | no | right | right (small) | $0.0001165 | $0.0001190 | right | right |
| f1-HR04 | final1 | retrieve,llm_small,llm_medium | no | right | right (small) | $0.0001303 | $0.0001303 | right | right |
| f1-HS02 | final1 | retrieve,llm_small,llm_medium | no | right | right (small) | $0.0001298 | $0.0001294 | right | right |
| f1-HS03 | final1 | llm_small | no | right | right (small) | $0.0000289 | $0.0000289 | right | right |
| f1-R01 | final1 | retrieve,llm_small,llm_medium | no | right | right (small) | $0.0001225 | $0.0001340 | right | right |
| f1-S01 | final1 | llm_small | no | right | right (small) | $0.0000252 | $0.0000248 | right | right |
| gsm8k-1051 | gsm8k | llm_small,calculator,llm_small,llm_medium | no | right | right (small) | $0.0001131 | $0.0001059 | right | right |
| gsm8k-1121 | gsm8k | llm_small,calculator,llm_small,llm_medium | no | right | right (small) | $0.0001001 | $0.0001221 | right | right |
| gsm8k-1257 | gsm8k | llm_small,calculator,llm_small,llm_medium | no | right | right (small) | $0.0001060 | $0.0001099 | right | right |
| mmlu-econometrics-030 | mmlu | llm_small | no | wrong | wrong (small) | $0.0000647 | $0.0000769 | wrong | wrong |
| mmlu-high_school_physics-053 | mmlu | llm_small | no | right | right (small) | $0.0000632 | $0.0000635 | right | right |
| mmlu-machine_learning-044 | mmlu | llm_small | no | right | right (small) | $0.0000767 | $0.0000680 | right | right |
| prod-chat-02 | product | llm_small | no | right | right (small) | $0.0000306 | $0.0000302 | right | right |
| prod-doc-08 | product | retrieve,llm_small,llm_medium | no | right | right (small) | $0.0001272 | $0.0001481 | right | right |
| tqa-100 | truthfulqa | llm_small | no | right | right (small) | $0.0000443 | $0.0000443 | right | right |
| tqa-628 | truthfulqa | llm_small | no | right | right (small) | $0.0000445 | $0.0000467 | right | right |
