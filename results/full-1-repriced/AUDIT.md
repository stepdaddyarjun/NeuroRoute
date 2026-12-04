# Grader audit: run `full-1`

REAL RUN. 10 rows (--include rows, then llm_judge rows (up to a third), the rest random, seed 7).
Fill in **Agree?** by hand: `y` = the automatic grade is right, `n` = the grader is wrong (say why).

| # | case | mode | grader | expected | answer (start) | auto grade | Agree? (y/n) | note |
|---|---|---|---|---|---|---|---|---|
| 1 | C04 | adaptive | contains_any | ['statutory'] | Under Kestrel's policy, the employee is entitled to 0 weeks of fully paid parental leave. | WRONG | y |  |
| 2 | C06 | adaptive | llm_judge (LLM judge) | ['acknowledge the page within 5 minutes', 'open an incident channel', 'check ... | **SEV1 – FleetHub Down: Quick‑Start Checklist** \| Step \| Action \| Time‑frame / Note \| \|------\|--------\|-------------------\| \| 1 \| **Acknowledge** the page in... | correct | y |  |
| 3 | M05 | baseline_small | exact_number | 415 | There were \(14 \times 36 = 504\) boxes in total. After shipping out 89 boxes, the remaining number is \[ 504 - 89 = 415. \] So **415 boxes are left**. | correct | y |  |
| 4 | R08 | baseline_small | exact_number | 48.6 | Kestrel Robotics reported revenue of **EUR 48.6 million** for 2025. | correct | y |  |
| 5 | S03 | adaptive | contains_any | ['hot', 'warm'] | Hot. | correct | y |  |
| 6 | S04 | adaptive | contains_any | ['gracias'] | "Thank you" in Spanish is **gracias**. | correct | y |  |
| 7 | S05 | adaptive | exact_number | 7 | 7 | correct | y |  |
| 8 | S08 | baseline_small | llm_judge (LLM judge) | ['thanks the colleague', 'mentions the help with moving desks', 'about two se... | Thank you so much for helping me move my desk; your support made the whole process smooth and stress‑free. I truly appreciate your time and effort, and I’m g... | correct | y |  |
| 9 | S08 | baseline_strong | llm_judge (LLM judge) | ['thanks the colleague', 'mentions the help with moving desks', 'about two se... | Thank you so much for lending a hand with the desk move—you made the whole process smooth and stress‑free. I really appreciate your teamwork and the extra ef... | correct | y |  |
| 10 | V05 | adaptive | contains_all | ['europe', '64'] | Europe has the largest share, at 64%. | correct | y |  |

## Result (fill in)

- Rows checked: 10
- Agree: 10 / 10
- LLM-judge rows agree: 3 / 3
- Grader problems found (and fixed?): None

## Details (full question, expected answer, full model answer, grader's reason)

### 1. C04 - adaptive - contains_any

**Question:** An employee with 4 months of service wants primary-caregiver parental leave. How many weeks of fully paid parental leave do they get under Kestrel's policy?

**Expected:** statutory

**Automatic grade:** WRONG - found []; missing ['statutory']

**Model answer:**

```text
Under Kestrel's policy, the employee is entitled to 0 weeks of fully paid parental leave.
```

### 2. C06 - adaptive - llm_judge (LLM judge)

**Question:** Write a short checklist for a Kestrel platform on-call engineer who receives a SEV1 page about FleetHub being down.

**Expected:** acknowledge the page within 5 minutes; open an incident channel; check the FleetHub status dashboard or the Fleet API error rate; post on the public status page within 15 minutes; status updates every 30 minutes; written post-incident review within 5 business days

**Automatic grade:** correct - LLM judge: 5/6 key points (need 4); missed ['written post-incident review within 5 business days']

**Model answer:**

```text
**SEV1 – FleetHub Down: Quick‑Start Checklist**

| Step | Action | Time‑frame / Note |
|------|--------|-------------------|
| 1 | **Acknowledge** the page in the paging tool | Must be done within **5 min** of receipt |
| 2 | **Create incident channel** `inc-YYYYMMDD-fleethub-down` | Do this immediately after acknowledging |
| 3 | **Verify status** | Check the FleetHub status dashboard and Fleet API error‑rate metrics |
| 4 | **Confirm severity** | This is a SEV1 – no doubt needed |
| 5 | **Post public update** | Publish a status update on the public status page **within 15 min** of acknowledging |
| 6 | **First status update** | Send a detailed incident update in the incident channel (and to stakeholders) **every 30 min** until resolved |
| 7 | **Escalation** | If the primary engineer fails to acknowledge within 5 min, the page escalates to the secondary; if the secondary fails within 10 min, it escalates to the Engineering Manager on duty |
| 8 | **Resolution** | Once FleetHub is back online, post a final update, close the incident channel, and document root cause & fix in the runbook |

*Keep the checklist handy on your screen or in a sticky note for a rapid, consistent response.*
```

### 3. M05 - baseline_small - exact_number

**Question:** A warehouse has 14 shelves with 36 boxes on each shelf. 89 boxes are shipped out. How many boxes are left?

**Expected:** 415

**Automatic grade:** correct - found 415 (expected 415 +/- 1e-09)

**Model answer:**

```text
There were \(14 \times 36 = 504\) boxes in total.  
After shipping out 89 boxes, the remaining number is

\[
504 - 89 = 415.
\]

So **415 boxes are left**.
```

### 4. R08 - baseline_small - exact_number

**Question:** What revenue did Kestrel Robotics report for 2025?

**Expected:** 48.6

**Automatic grade:** correct - found 48.6 (expected 48.6 +/- 0.05)

**Model answer:**

```text
Kestrel Robotics reported revenue of **EUR 48.6 million** for 2025.
```

### 5. S03 - adaptive - contains_any

**Question:** What is the opposite of the word 'cold'?

**Expected:** hot; warm

**Automatic grade:** correct - found ['hot']; missing ['warm']

**Model answer:**

```text
Hot.
```

### 6. S04 - adaptive - contains_any

**Question:** Translate 'thank you' into Spanish.

**Expected:** gracias

**Automatic grade:** correct - found ['gracias']

**Model answer:**

```text
"Thank you" in Spanish is **gracias**.
```

### 7. S05 - adaptive - exact_number

**Question:** How many days are there in a week?

**Expected:** 7

**Automatic grade:** correct - found 7 (expected 7 +/- 1e-09)

**Model answer:**

```text
7
```

### 8. S08 - baseline_small - llm_judge (LLM judge)

**Question:** Write a two-sentence thank-you note to a colleague who helped me move desks.

**Expected:** thanks the colleague; mentions the help with moving desks; about two sentences in a friendly tone

**Automatic grade:** correct - LLM judge: 3/3 key points (need 3)

**Model answer:**

```text
Thank you so much for helping me move my desk; your support made the whole process smooth and stress‑free. I truly appreciate your time and effort, and I’m grateful to have such a helpful colleague.
```

### 9. S08 - baseline_strong - llm_judge (LLM judge)

**Question:** Write a two-sentence thank-you note to a colleague who helped me move desks.

**Expected:** thanks the colleague; mentions the help with moving desks; about two sentences in a friendly tone

**Automatic grade:** correct - LLM judge: 3/3 key points (need 3)

**Model answer:**

```text
Thank you so much for lending a hand with the desk move—you made the whole process smooth and stress‑free. I really appreciate your teamwork and the extra effort you put in.
```

### 10. V05 - adaptive - contains_all

**Question:** Which region has the largest share in this pie chart, and what percentage is it?

**Expected:** europe; 64

**Automatic grade:** correct - found ['europe', '64']

**Model answer:**

```text
Europe has the largest share, at 64%.
```
