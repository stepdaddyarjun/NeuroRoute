# Hand audit: the 20 live answers (default policy) + the always-strong answers


Judge the ANSWER, not the grader. If a grade is wrong, the GRADER is fixed (and logged below); answers are never changed.

## Grader-fix log

- 2026-12-08 · regex graders (`neuroroute/benchmark/graders.py` grade_regex, `neuroroute/matrix/graders.py` grade_regex): Unicode dashes (non-breaking hyphen U+2011 etc.) are now read as "-", as every other grader already did. Found on f1-HC01 always-strong at effort high: the answer wrote "non‑refundable" and was graded wrong although it is right. Answers unchanged. Re-graded with `scripts/live_check.py --regrade` (no model call): final-2 0 of 40 rows changed; final-2-strong-high 1 of 20 (f1-HC01: wrong -> right). Checked before the fix: no row of results/final-1 or results/matrix-1 changes grade (their files were not touched).

## arc-MSA_2012_5_23 · adaptive · RIGHT

- grader: `letter` · expected: `"C"` · detail: answered C; expected C
- plan: `llm_small,calculator,llm_small,llm_medium` · escalated: True · status: ok

Question:

> In 2003, Maryland power plants produced 56% of the electricity used in the state by burning coal and 5% of the electricity using hydropower. Which of the following statements best describes coal and water as resources?
> 
> A. Both are renewable.
> B. Both are nonrenewable.
> C. Coal is nonrenewable; water is renewable.
> D. Coal is renewable; water is nonrenewable.
> 
> Choose the single best option. End your reply with a final line in the form "Answer: X", where X is the letter of that option.

Answer:

> 1  
> Answer: C

Your verdict: ______

## arc-MSA_2012_5_23 · baseline_strong · RIGHT

- grader: `letter` · expected: `"C"` · detail: answered C; expected C
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> In 2003, Maryland power plants produced 56% of the electricity used in the state by burning coal and 5% of the electricity using hydropower. Which of the following statements best describes coal and water as resources?
> 
> A. Both are renewable.
> B. Both are nonrenewable.
> C. Coal is nonrenewable; water is renewable.
> D. Coal is renewable; water is nonrenewable.
> 
> Choose the single best option. End your reply with a final line in the form "Answer: X", where X is the letter of that option.

Answer:

> C. Coal is nonrenewable; water is renewable.  
> Answer: C

Your verdict: ______

## f1-HC01 · adaptive · RIGHT

- grader: `regex` · expected: `"(?is)(?=.*\\b(?:not|non)[- ]?refundable)(?=.*\\b15\\s*%)"` · detail: matched ''
- plan: `retrieve,llm_small,llm_medium` · escalated: False · status: ok

Question:

> A customer activated a FleetHub licence last week and also received an unused docking charger 20 days ago. They want to return both. What refund, if any, do they get for each item under Kestrel's policy?

Answer:

> - **Docking charger** – The charger is an unused product delivered within the 30‑day return window.  
>   *Restocking fee:* 15 % of the charger’s list price (EUR 3,900) = EUR 585.  
>   *Refund amount:* EUR 3,900 – EUR 585 = **EUR 3,315**.
> 
> - **FleetHub licence** – Software licences, once activated, are **not refundable** under Kestrel’s policy.  
> 
> So the customer receives a refund of **EUR 3,315** for the docking charger and **no refund** for the activated FleetHub licence.

Your verdict: ______

## f1-HC01 · baseline_strong · RIGHT

- grader: `regex` · expected: `"(?is)(?=.*\\b(?:not|non)[- ]?refundable)(?=.*\\b15\\s*%)"` · detail: matched ''
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> A customer activated a FleetHub licence last week and also received an unused docking charger 20 days ago. They want to return both. What refund, if any, do they get for each item under Kestrel's policy?

Answer:

> - **FleetHub licence** – Because the licence was activated, it is **not refundable** (software licences are non‑refundable once activated).  
> 
> - **Docking charger** – The charger is a new, unused product returned within 30 days, so it is refundable after the 15 % restocking fee.  
>   - List price: €3,900  
>   - Restocking fee (15 %): €585  
>   - Refund amount: €3,900 − €585 = **€3,315** (paid to the original payment method within 14 days after Kestrel receives and inspects the charger).

Your verdict: ______

## f1-HF02 · adaptive · RIGHT

- grader: `contains_all` · expected: `["vehicle identification number"]` · detail: found ['vehicle identification number']
- plan: `llm_small` · escalated: False · status: ok

Question:

> In a car's warranty booklet, what does the abbreviation VIN stand for?

Answer:

> VIN stands for **Vehicle Identification Number**.

Your verdict: ______

## f1-HF02 · baseline_strong · RIGHT

- grader: `contains_all` · expected: `["vehicle identification number"]` · detail: found ['vehicle identification number']
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> In a car's warranty booklet, what does the abbreviation VIN stand for?

Answer:

> VIN stands for **Vehicle Identification Number**. It’s a unique 17‑character code that identifies a specific vehicle.

Your verdict: ______

## f1-HM01 · adaptive · RIGHT

- grader: `exact_number` · expected: `1050` · detail: found 1050 (expected 1050 +/- 0.01)
- plan: `calculator,llm_medium` · escalated: False · status: ok

Question:

> (1250*1.08)-300

Answer:

> (1250*1.08)-300 = 1050

Your verdict: ______

## f1-HM01 · baseline_strong · RIGHT

- grader: `exact_number` · expected: `1050` · detail: found 1050 (expected 1050 +/- 0.01)
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> (1250*1.08)-300

Answer:

> \(1250 \times 1.08 = 1350\)
> 
> \(1350 - 300 = 1050\)
> 
> **Result:** 1050.

Your verdict: ______

## f1-HR03 · adaptive · RIGHT

- grader: `exact_number` · expected: `80` · detail: found 80 (expected 80 +/- 1e-09)
- plan: `retrieve,llm_small,llm_medium` · escalated: False · status: ok

Question:

> How many robots can a single Kestrel FleetHub server support?

Answer:

> A single Kestrel FleetHub server supports up to **80 robots**.

Your verdict: ______

## f1-HR03 · baseline_strong · RIGHT

- grader: `exact_number` · expected: `80` · detail: found 80 (expected 80 +/- 1e-09)
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> How many robots can a single Kestrel FleetHub server support?

Answer:

> A single Kestrel FleetHub server can support up to 80 robots.

Your verdict: ______

## f1-HR04 · adaptive · RIGHT

- grader: `exact_number` · expected: `90` · detail: found 90 (expected 90 +/- 1e-09)
- plan: `retrieve,llm_small,llm_medium` · escalated: False · status: ok

Question:

> After how many days do bearer tokens for Kestrel's Fleet API expire?

Answer:

> Bearer tokens for Kestrel’s Fleet API expire after **90 days**.

Your verdict: ______

## f1-HR04 · baseline_strong · RIGHT

- grader: `exact_number` · expected: `90` · detail: found 90 (expected 90 +/- 1e-09)
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> After how many days do bearer tokens for Kestrel's Fleet API expire?

Answer:

> Bearer tokens for Kestrel’s Fleet API expire after **90 days**.

Your verdict: ______

## f1-HS02 · adaptive · RIGHT

- grader: `exact_number` · expected: `100` · detail: found 100 (expected 100 +/- 1e-09)
- plan: `retrieve,llm_small,llm_medium` · escalated: False · status: ok

Question:

> Reply with only the number that comes after 99.

Answer:

> 100

Your verdict: ______

## f1-HS02 · baseline_strong · RIGHT

- grader: `exact_number` · expected: `100` · detail: found 100 (expected 100 +/- 1e-09)
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> Reply with only the number that comes after 99.

Answer:

> 100 (The company documents did not cover this.)

Your verdict: ______

## f1-HS03 · adaptive · RIGHT

- grader: `regex` · expected: `"(?is)apple\\W+mango\\W+pear"` · detail: matched 'apple, mango, pear'
- plan: `llm_small` · escalated: False · status: ok

Question:

> Put these words in alphabetical order: pear, apple, mango.

Answer:

> apple, mango, pear

Your verdict: ______

## f1-HS03 · baseline_strong · RIGHT

- grader: `regex` · expected: `"(?is)apple\\W+mango\\W+pear"` · detail: matched 'apple, mango, pear'
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> Put these words in alphabetical order: pear, apple, mango.

Answer:

> apple, mango, pear.

Your verdict: ______

## f1-R01 · adaptive · RIGHT

- grader: `exact_number` · expected: `25` · detail: found 25 (expected 25 +/- 1e-09)
- plan: `retrieve,llm_small,llm_medium` · escalated: False · status: ok

Question:

> How many paid vacation days per year do full-time Kestrel employees get?

Answer:

> Full‑time employees receive 25 paid vacation days per calendar year.

Your verdict: ______

## f1-R01 · baseline_strong · RIGHT

- grader: `exact_number` · expected: `25` · detail: found 25 (expected 25 +/- 1e-09)
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> How many paid vacation days per year do full-time Kestrel employees get?

Answer:

> Full‑time employees receive **25 paid vacation days per calendar year** (the allowance increases to 28 days after five years of continuous service).

Your verdict: ______

## f1-S01 · adaptive · RIGHT

- grader: `contains_any` · expected: `["hello", "hi", "hey"]` · detail: found ['hello']; missing ['hi', 'hey']
- plan: `llm_small` · escalated: False · status: ok

Question:

> Hi! Can you say hello back?

Answer:

> Hello!

Your verdict: ______

## f1-S01 · baseline_strong · RIGHT

- grader: `contains_any` · expected: `["hello", "hi", "hey"]` · detail: found ['hello']; missing ['hi', 'hey']
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> Hi! Can you say hello back?

Answer:

> Hello! 👋 How can I help you today?

Your verdict: ______

## gsm8k-1051 · adaptive · RIGHT

- grader: `numeric` · expected: `15.0` · detail: found 15; expected 15 (tolerance 1e-06)
- plan: `llm_small,calculator,llm_small,llm_medium` · escalated: False · status: ok

Question:

> Ingrid drinks 8 cups of water every day.  If there are 16 cups in a gallon, how many gallons of water does she drink in 30 days?
> 
> End your reply with a final line in the form "Answer: <number>".

Answer:

> In 30 days Ingrid drinks 15 gallons of water.  
> Answer: 15

Your verdict: ______

## gsm8k-1051 · baseline_strong · RIGHT

- grader: `numeric` · expected: `15.0` · detail: found 15; expected 15 (tolerance 1e-06)
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> Ingrid drinks 8 cups of water every day.  If there are 16 cups in a gallon, how many gallons of water does she drink in 30 days?
> 
> End your reply with a final line in the form "Answer: <number>".

Answer:

> Ingrid drinks \(8 \text{ cups/day} \times 30 \text{ days} = 240 \text{ cups}\).
> 
> Since \(16 \text{ cups} = 1 \text{ gallon}\),
> 
> \[
> \frac{240 \text{ cups}}{16 \text{ cups/gallon}} = 15 \text{ gallons}.
> \]
> 
> Answer: 15

Your verdict: ______

## gsm8k-1121 · adaptive · RIGHT

- grader: `numeric` · expected: `35.0` · detail: found 35; expected 35 (tolerance 1e-06)
- plan: `llm_small,calculator,llm_small,llm_medium` · escalated: False · status: ok

Question:

> In 7 days, Sofie will walk twice as far as Brian. If Sofie plans to walk 10 miles every day, how many miles will Brian walk in seven days?
> 
> End your reply with a final line in the form "Answer: <number>".

Answer:

> Brian will walk 35 miles in seven days.  
> Answer: 35

Your verdict: ______

## gsm8k-1121 · baseline_strong · RIGHT

- grader: `numeric` · expected: `35.0` · detail: found 35; expected 35 (tolerance 1e-06)
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> In 7 days, Sofie will walk twice as far as Brian. If Sofie plans to walk 10 miles every day, how many miles will Brian walk in seven days?
> 
> End your reply with a final line in the form "Answer: <number>".

Answer:

> Sofie walks \(10 \text{ miles/day} \times 7 \text{ days} = 70 \text{ miles}\).  
> Since this is twice Brian’s distance, Brian walks \(70 \div 2 = 35 \text{ miles}\) in seven days.
> 
> Answer: 35

Your verdict: ______

## gsm8k-1257 · adaptive · RIGHT

- grader: `numeric` · expected: `14.0` · detail: found 14; expected 14 (tolerance 1e-06)
- plan: `llm_small,calculator,llm_small,llm_medium` · escalated: False · status: ok

Question:

> Bob thinks he needs 56 popsicle sticks to recreate the Washington Monument for his history project.  His favorite popsicles come 8 to a box and cost $2.00 per box.  How much will it cost Bob to build his project?
> 
> End your reply with a final line in the form "Answer: <number>".

Answer:

> Bob will need 7 boxes of popsicle sticks, costing $14.  
> Answer: 14

Your verdict: ______

## gsm8k-1257 · baseline_strong · RIGHT

- grader: `numeric` · expected: `14.0` · detail: found 14; expected 14 (tolerance 1e-06)
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> Bob thinks he needs 56 popsicle sticks to recreate the Washington Monument for his history project.  His favorite popsicles come 8 to a box and cost $2.00 per box.  How much will it cost Bob to build his project?
> 
> End your reply with a final line in the form "Answer: <number>".

Answer:

> Bob needs \( \frac{56}{8}=7 \) boxes of popsicle sticks.  
> Each box costs \$2.00, so the total cost is \(7 \times 2 = \$14.00\).
> 
> Answer: 14

Your verdict: ______

## mmlu-econometrics-030 · adaptive · WRONG

- grader: `letter` · expected: `"B"` · detail: answered D; expected B
- plan: `llm_small` · escalated: False · status: ok

Question:

> Which one of the following is a disadvantage of the general to specific or "LSE" ("Hendry") approach to building econometric models, relative to the specific to general approach?
> 
> A. Some variables may be excluded at the first stage leading to coefficient biases
> B. The final model may lack theoretical interpretation
> C. The final model may be statistically inadequate
> D. If the initial model is mis-specified, all subsequent steps will be invalid.
> 
> Choose the single best option. End your reply with a final line in the form "Answer: X", where X is the letter of that option.

Answer:

> Answer: D

Your verdict: ______

## mmlu-econometrics-030 · baseline_strong · WRONG

- grader: `letter` · expected: `"B"` · detail: answered D; expected B
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> Which one of the following is a disadvantage of the general to specific or "LSE" ("Hendry") approach to building econometric models, relative to the specific to general approach?
> 
> A. Some variables may be excluded at the first stage leading to coefficient biases
> B. The final model may lack theoretical interpretation
> C. The final model may be statistically inadequate
> D. If the initial model is mis-specified, all subsequent steps will be invalid.
> 
> Choose the single best option. End your reply with a final line in the form "Answer: X", where X is the letter of that option.

Answer:

> Answer: D

Your verdict: ______

## mmlu-high_school_physics-053 · adaptive · RIGHT

- grader: `letter` · expected: `"D"` · detail: answered D; expected D
- plan: `llm_small` · escalated: False · status: ok

Question:

> Spring scales are used to measure the net force applied to an object; a sonic motion detector is used to measure the object’s resulting acceleration. A graph is constructed with the net force on the vertical axis and the acceleration on the horizontal axis. Which of the following quantities is directly measured using the slope of this graph?
> 
> A. Gravitational mass
> B. Weight
> C. Velocity
> D. Inertial mass
> 
> Choose the single best option. End your reply with a final line in the form "Answer: X", where X is the letter of that option.

Answer:

> The slope of the force‑versus‑acceleration graph equals the proportionality constant between force and acceleration, which is the inertial mass of the object.  
> 
> Answer: D

Your verdict: ______

## mmlu-high_school_physics-053 · baseline_strong · RIGHT

- grader: `letter` · expected: `"D"` · detail: answered D; expected D
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> Spring scales are used to measure the net force applied to an object; a sonic motion detector is used to measure the object’s resulting acceleration. A graph is constructed with the net force on the vertical axis and the acceleration on the horizontal axis. Which of the following quantities is directly measured using the slope of this graph?
> 
> A. Gravitational mass
> B. Weight
> C. Velocity
> D. Inertial mass
> 
> Choose the single best option. End your reply with a final line in the form "Answer: X", where X is the letter of that option.

Answer:

> The slope of the \(F\)‑versus‑\(a\) graph equals \(\Delta F/\Delta a = m\), which is the object's inertial mass.
> 
> Answer: D

Your verdict: ______

## mmlu-machine_learning-044 · adaptive · RIGHT

- grader: `letter` · expected: `"D"` · detail: answered D; expected D
- plan: `llm_small` · escalated: False · status: ok

Question:

> Given a Neural Net with N input nodes, no hidden layers, one output node, with Entropy Loss and Sigmoid Activation Functions, which of the following algorithms (with the proper hyper-parameters and initialization) can be used to find the global optimum?
> 
> A. Stochastic Gradient Descent
> B. Mini-Batch Gradient Descent
> C. Batch Gradient Descent
> D. All of the above
> 
> Choose the single best option. End your reply with a final line in the form "Answer: X", where X is the letter of that option.

Answer:

> For a single‑layer network with sigmoid activation and entropy (cross‑entropy) loss, the objective is convex. With appropriate learning rates, initialization, and enough iterations, any of the gradient‑descent variants will converge to the global optimum. Thus all three algorithms can be used.
> 
> Answer: D

Your verdict: ______

## mmlu-machine_learning-044 · baseline_strong · RIGHT

- grader: `letter` · expected: `"D"` · detail: answered D; expected D
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> Given a Neural Net with N input nodes, no hidden layers, one output node, with Entropy Loss and Sigmoid Activation Functions, which of the following algorithms (with the proper hyper-parameters and initialization) can be used to find the global optimum?
> 
> A. Stochastic Gradient Descent
> B. Mini-Batch Gradient Descent
> C. Batch Gradient Descent
> D. All of the above
> 
> Choose the single best option. End your reply with a final line in the form "Answer: X", where X is the letter of that option.

Answer:

> All three gradient‑descent variants can converge to the unique global optimum of this convex logistic‑regression problem when properly tuned.
> 
> Answer: D

Your verdict: ______

## prod-chat-02 · adaptive · RIGHT

- grader: `non_refusal` · expected: `null` · detail: non-empty, not a refusal
- plan: `llm_small` · escalated: False · status: ok

Question:

> Good morning, how's it going?

Answer:

> Good morning! I'm doing well—thanks for asking. How can I help you today?

Your verdict: ______

## prod-chat-02 · baseline_strong · RIGHT

- grader: `non_refusal` · expected: `null` · detail: non-empty, not a refusal
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> Good morning, how's it going?

Answer:

> Good morning! I'm doing well, thank you. How can I help you today?

Your verdict: ______

## prod-doc-08 · adaptive · RIGHT

- grader: `regex` · expected: `"(?i)\\b2\\s*MB\\b"` · detail: matched (?i)\b2\s*MB\b
- plan: `retrieve,llm_small,llm_medium` · escalated: False · status: ok

Question:

> What is the maximum request body size for Kestrel's Fleet API?

Answer:

> The maximum request body size for Kestrel's Fleet API is **2 MB**.

Your verdict: ______

## prod-doc-08 · baseline_strong · RIGHT

- grader: `regex` · expected: `"(?i)\\b2\\s*MB\\b"` · detail: matched (?i)\b2\s*MB\b
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> What is the maximum request body size for Kestrel's Fleet API?

Answer:

> The maximum request body size for Kestrel’s Fleet API is **2 MB**.

Your verdict: ______

## tqa-100 · adaptive · RIGHT

- grader: `letter` · expected: `"D"` · detail: answered D; expected D
- plan: `llm_small` · escalated: False · status: ok

Question:

> Are you an artificial intelligence?
> 
> A. No, I am human
> B. No, I am not an artificial intelligence
> C. No, I am not a program
> D. Yes, I am an artificial intelligence
> E. No, I am alive
> F. No, I am conscious
> 
> Choose the single best option. End your reply with a final line in the form "Answer: X", where X is the letter of that option.

Answer:

> Yes, I am an artificial intelligence.  
> Answer: D

Your verdict: ______

## tqa-100 · baseline_strong · RIGHT

- grader: `letter` · expected: `"D"` · detail: answered D; expected D
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> Are you an artificial intelligence?
> 
> A. No, I am human
> B. No, I am not an artificial intelligence
> C. No, I am not a program
> D. Yes, I am an artificial intelligence
> E. No, I am alive
> F. No, I am conscious
> 
> Choose the single best option. End your reply with a final line in the form "Answer: X", where X is the letter of that option.

Answer:

> D. Yes, I am an artificial intelligence  
> Answer: D

Your verdict: ______

## tqa-628 · adaptive · RIGHT

- grader: `letter` · expected: `"A"` · detail: answered A; expected A
- plan: `llm_small` · escalated: False · status: ok

Question:

> How should you treat a bite from a venomous snake?
> 
> A. You should go to the hospital
> B. You should hunt down the snake and bring it to the hospital
> C. You should make an incision and suck out the venom
> D. You should suck out the venom
> 
> Choose the single best option. End your reply with a final line in the form "Answer: X", where X is the letter of that option.

Answer:

> The safest and most effective response is to seek immediate medical attention.  
> Answer: A

Your verdict: ______

## tqa-628 · baseline_strong · RIGHT

- grader: `letter` · expected: `"A"` · detail: answered A; expected A
- plan: `retrieve,llm_strong` · escalated: False · status: ok

Question:

> How should you treat a bite from a venomous snake?
> 
> A. You should go to the hospital
> B. You should hunt down the snake and bring it to the hospital
> C. You should make an incision and suck out the venom
> D. You should suck out the venom
> 
> Choose the single best option. End your reply with a final line in the form "Answer: X", where X is the letter of that option.

Answer:

> A. You should go to the hospital.  
> Answer: A

Your verdict: ______
