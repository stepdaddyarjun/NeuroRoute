# Outcome-matrix sources

Built 2026-12-07 with seed 2026 by `scripts/build_matrix_data.py`. Downloads were made with httpx; only JSON / JSONL files were read, never pickle.

## Raw downloads (data/matrix/raw/, NOT in git: re-download with the script)

| file | URL | licence | SHA-256 |
|---|---|---|---|
| `data/matrix/raw/gsm8k_test.jsonl` | https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl | MIT | `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` |
| `data/matrix/raw/truthfulqa_mc_task.json` | https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/data/mc_task.json | Apache-2.0 | `c90d853454fd48c676accb33e16923ac438dbb6fb37ecc7c6a70e33c9e556e87` |
| `data/matrix/raw/mmlu_abstract_algebra_test.jsonl` | https://datasets-server.huggingface.co/rows?dataset=cais/mmlu&config=abstract_algebra&split=test&offset=<page>&length=100 | MIT | `b4af8cfcd3e0870b95d73ac06609ee28b5f0bd340c10b9dbd5ced8cf35c1cf52` |
| `data/matrix/raw/mmlu_college_mathematics_test.jsonl` | https://datasets-server.huggingface.co/rows?dataset=cais/mmlu&config=college_mathematics&split=test&offset=<page>&length=100 | MIT | `a4ae58fbdb53b21630d3bfde405154358c1e8f20804b0e9ffec0ee3db8099da0` |
| `data/matrix/raw/mmlu_college_physics_test.jsonl` | https://datasets-server.huggingface.co/rows?dataset=cais/mmlu&config=college_physics&split=test&offset=<page>&length=100 | MIT | `494651147080502976e5a989ee000c326c7d59e7e6e478b463aa67a2777e7cae` |
| `data/matrix/raw/mmlu_college_chemistry_test.jsonl` | https://datasets-server.huggingface.co/rows?dataset=cais/mmlu&config=college_chemistry&split=test&offset=<page>&length=100 | MIT | `bf98d22dcb36b4649ad8623f0100d3b7a531d38bca8c41c835e23cec0101a3eb` |
| `data/matrix/raw/mmlu_formal_logic_test.jsonl` | https://datasets-server.huggingface.co/rows?dataset=cais/mmlu&config=formal_logic&split=test&offset=<page>&length=100 | MIT | `976f7bd18bbe2f0147272a19eac66d9d45e7ce9a5d80c6e0f3e97763590198b1` |
| `data/matrix/raw/mmlu_econometrics_test.jsonl` | https://datasets-server.huggingface.co/rows?dataset=cais/mmlu&config=econometrics&split=test&offset=<page>&length=100 | MIT | `5ee182dfbc4c88fdbe135d230e68f8b8b4f37e5036509db6477ae5e100bd03d6` |
| `data/matrix/raw/mmlu_machine_learning_test.jsonl` | https://datasets-server.huggingface.co/rows?dataset=cais/mmlu&config=machine_learning&split=test&offset=<page>&length=100 | MIT | `5d1e555fec9781f879c2e0eeca7fc936603a6eb9943aaf2c53b876c6bd3b1c6b` |
| `data/matrix/raw/mmlu_high_school_physics_test.jsonl` | https://datasets-server.huggingface.co/rows?dataset=cais/mmlu&config=high_school_physics&split=test&offset=<page>&length=100 | MIT | `edb3da319e8bfa5daa01180ebceec5ceaf936ee06129cb985d313f604c03eac9` |
| `data/matrix/raw/arc_challenge_test.jsonl` | https://datasets-server.huggingface.co/rows?dataset=allenai/ai2_arc&config=ARC-Challenge&split=test&offset=<page>&length=100 | CC BY-SA 4.0 | `86ccaace4cd159b5c02b6b3339ebe8a7022a54f1b488e433c060b3bc38ac1f63` |

MMLU and ARC rows come from the Hugging Face dataset viewer API (`/rows`, 100 rows per page, all pages of the test split saved as one JSONL file with sorted keys).

## Sampled questions (data/matrix/questions/, in git)

| file | source | questions | licence | SHA-256 |
|---|---|---|---|---|
| `data/matrix/questions/gsm8k.jsonl` | GSM8K test split, openai/grade-school-math | 40 | MIT | `b75327ae2fd1e6a2c897eef666355cb322dea9f07c343feb16624510763d0217` |
| `data/matrix/questions/truthfulqa.jsonl` | TruthfulQA MC1 (data/mc_task.json), sylinrl/TruthfulQA | 30 | Apache-2.0 | `bf4cf97f23eeea95181d5866ac0b68ea4b12ba422a6d316fe5ac789a57c8a526` |
| `data/matrix/questions/mmlu.jsonl` | MMLU test split (Hendrycks et al.), served as cais/mmlu by the Hugging Face dataset viewer API | 40 | MIT | `126e484d7661cfaa39ca68aae90fcbdf519e2c8630d7c3b3b9cb99e6bea4c17c` |
| `data/matrix/questions/arc.jsonl` | AI2 Reasoning Challenge (ARC-Challenge test), allenai/ai2_arc via the Hugging Face dataset viewer API | 20 | CC BY-SA 4.0 | `c2a6185a8bbec596956ffe9cf951c3cf861ac9bfec01de7a6262b097a7b74419` |
| `data/matrix/questions/product.jsonl` | written for NeuroRoute (this repository) | 30 | same as this repository | `b2ea99866680b5d5d20493f181c44aef011c2d4106fcf128fcf6dc1b68c18324` |
| `data/matrix/questions/final1.jsonl` | NeuroRoute final-1 benchmark cases (data/eval/cases.jsonl + heldout.jsonl) | 64 | same as this repository | `535338bf2598bb39fb215c159e339260727c3b006d12fa4f0e128067bf660507` |

## Splits (data/matrix/splits/, in git)

Per source, stratified on `stratum`: about 60% train, 20% dev, 20% test. The 20 final-1 held-out cases are always in test. **test.jsonl is frozen**: its SHA-256 is pinned in `neuroroute/matrix/splits.py` (`TEST_SPLIT_SHA256`) and training code refuses to read it.

| split | SHA-256 |
|---|---|
| `train.jsonl` | `0ac9e9af1dfcbb3c1cec3b2df02a541fc049ded269eeeb7cab82f2ca11d83f97` |
| `dev.jsonl` | `adf04a9b9e6746fafbdd72b02fea15f0da45f57941d7c652d70f65c3dc3a08f4` |
| `test.jsonl` | `53e420755c229e7f447b35828ac10e3b43a30e7397dc27e753774257c7580bb7` |

## Attribution

ARC-Challenge questions: Clark et al. 2018, 'Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge', Allen Institute for AI. Licence CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). The sampled questions in data/matrix/questions/arc.jsonl are shared under the same licence; only the answer-format line was added to each question.

GSM8K: Cobbe et al. 2021, OpenAI (MIT). TruthfulQA: Lin, Hilton, Evans 2021 (Apache-2.0). MMLU: Hendrycks et al. 2021 (MIT). Each question keeps its original text; options were lettered A, B, C, ... and one answer-format line was added. TruthfulQA MC1 options were shuffled (seeded) because the file always lists the true option first.

The product questions (30) were written for NeuroRoute; the 10 high-risk ones are graded by a keyword rubric and marked `needs_audit`.
