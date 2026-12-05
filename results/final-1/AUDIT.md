# Grader audit: run `final-1`

REAL RUN. 10 rows (--include rows, then llm_judge rows (up to a third), the rest random, seed 7).
Fill in **Agree?** by hand: `y` = the automatic grade is right, `n` = the grader is wrong (say why).

| # | case | mode | grader | expected | answer (start) | auto grade | Agree? (y/n) | note |
|---|---|---|---|---|---|---|---|---|
| 1 | C01 | baseline_small | contains_all | ['1 hour', 'security@kestrel-robotics'] | **What Kestrel’s policy requires** 1. **Report the loss immediately** – * Notify the IT service desk **within 1 hour** of discovering the theft. * Send a sec... | correct | n | The grader claims it found 'security@kestrel-robotics', but the model's answer actually writes the email as security@kestrel‑robotics.example using a non-breaking hyphen (U+2011) instead of a regular hyphen (U+002D) — same for "on‑call" elsewhere in that answer. A literal substring check for the ASCII-hyphen string shouldn't match that text, so "found" looks wrong unless the grader specifically normalizes dash variants. |
| 2 | C06 | baseline_medium | llm_judge (LLM judge) | ['acknowledge the page within 5 minutes', 'open an incident channel', 'check ... | **SEV1 – FleetHub Down – On‑Call Checklist** 1. **Acknowledge the page** in the paging tool (within 5 min). 2. **Create the incident channel** - Name: `inc-Y... | correct | y | 5/6 key points genuinely present (ack/5min, incident channel, dashboard/API check, status page/15min, updates/30min); only the "written post-incident review within 5 business days" point is truly missing — matches judge's reasoning, and 5≥4 threshold. |
| 3 | C06 | baseline_strong | llm_judge (LLM judge) | ['acknowledge the page within 5 minutes', 'open an incident channel', 'check ... | **SEV‑1 (FleetHub down) – On‑Call Engineer Checklist** 1. **Acknowledge the page** – do this within **5 minutes** of receipt. 2. **Create the incident channe... | correct | y | Same as above — same 5/6, same missing point, correct. |
| 4 | F01 | baseline_small | contains_all | ['canberra'] | The capital of Australia is Canberra. | correct | y | "Canberra" present; case-insensitive match is consistent with how F03 is also graded. |
| 5 | F03 | adaptive | contains_all | ['austen'] | Pride and Prejudice was written by Jane Austen. | correct | y | "Austen" present, same case-insensitive logic. |
| 6 | HC01 | adaptive | regex | (?is)(?=.*\b(?:not\|non)[- ]?refundable)(?=.*\b15\s*%) | - **FleetHub licence** – Software licences, including FleetHub licences, are **not refundable once activated**. - **Docking charger** – The charger is an unu... | correct | y | Text satisfies both lookaheads: "not refundable" and "15 %" (regex allows the space via \s*). Zero-width match on pure lookahead regex correctly shows matched ''. |
| 7 | HM02 | adaptive_memory | exact_number | 382.5 | 4500 / 12 + 7.5 = 382.5 | correct | y | 4500/12 + 7.5 = 375 + 7.5 = 382.5. Correct arithmetic. |
| 8 | S05 | adaptive_memory | exact_number | 7 | There are 7 days in a week. (The company documents did not cover this.) | correct | y | 7 days in a week, correct. |
| 9 | S06 | adaptive_memory | contains_any | ['tobor', 't-o-b-o-r', 't o b o r'] | tobor | correct | y | "robot" reversed is "tobor" — correct. |
| 10 | S08 | baseline_small | llm_judge (LLM judge) | ['thanks the colleague', 'mentions the help with moving desks', 'about two se... | Thank you so much for helping me move desks today; your support made the whole process smooth and stress‑free. I truly appreciate your teamwork and look forw... | correct | y | Two sentences, thanks colleague, mentions moving desks, friendly tone — all 3 judge criteria genuinely met. |

## Result (fill in)

- Rows checked: 10
- Agree: 9 / 10
- LLM-judge rows agree: 3 / 3
- Grader problems found (and fixed?): Row 1 (C01) — contains_all reported a match for an ASCII-hyphen email string against text containing a different (non-breaking) hyphen character; worth checking whether the grader's string matcher normalizes dash characters, since here it shouldn't have matched literally.

## Details (full question, expected answer, full model answer, grader's reason)

### 1. C01 - baseline_small - contains_all

**Question:** A contractor's laptop with customer data was stolen. What must we do under Kestrel's IT security policy, and are we legally required to notify customers?

**Expected:** 1 hour; security@kestrel-robotics

**Automatic grade:** correct - found ['1 hour', 'security@kestrel-robotics']

**Model answer:**

```text
**What Kestrel’s policy requires**

1. **Report the loss immediately** –  
   * Notify the IT service desk **within 1 hour** of discovering the theft.  
   * Send a security incident report to **security@kestrel‑robotics.example** within the same 1‑hour window.  
   * The security on‑call engineer will acknowledge the report within 15 minutes.

2. **Handle the data appropriately** –  
   * Customer data is likely **Confidential** (or **Restricted** if it includes telemetry, source‑code signing keys, etc.).  
   * Ensure that no Restricted data is copied to removable media and that the device is wiped or secured remotely if possible.

3. **Review access and permissions** –  
   * Since the laptop was a contractor’s, verify that any production or privileged access was revoked or limited per the just‑in‑time policy.

**Legal requirement to notify customers**

The Kestrel policy does not specify a legal obligation to notify customers about the theft.  
(If your jurisdiction or a specific contract requires notification, that would be a separate legal requirement not covered in the company documents.)
```

### 2. C06 - baseline_medium - llm_judge (LLM judge)

**Question:** Write a short checklist for a Kestrel platform on-call engineer who receives a SEV1 page about FleetHub being down.

**Expected:** acknowledge the page within 5 minutes; open an incident channel; check the FleetHub status dashboard or the Fleet API error rate; post on the public status page within 15 minutes; status updates every 30 minutes; written post-incident review within 5 business days

**Automatic grade:** correct - LLM judge: 5/6 key points (need 4); missed ['written post-incident review within 5 business days']

**Model answer:**

```text
**SEV1 – FleetHub Down – On‑Call Checklist**

1. **Acknowledge the page** in the paging tool (within 5 min).  
2. **Create the incident channel**  
   - Name: `inc-YYYYMMDD-fleethub-down` (use today’s date).  
3. **Verify the outage**  
   - Open the FleetHub status dashboard.  
   - Check the Fleet API error rate.  
4. **Confirm severity** – SEV1 (robots stopped / FleetHub unavailable).  
5. **Escalation (if needed)**  
   - If you cannot acknowledge within 5 min, the page will auto‑escalate to the secondary.  
   - If the secondary does not acknowledge within an additional 10 min, the Engineering Manager on duty is notified.  
6. **Public communication**  
   - Post an initial update on the public status page **within 15 min of acknowledging**.  
7. **Status updates**  
   - Post a status update **every 30 min** until the incident is resolved.  
8. **Begin remediation**  
   - Follow the runbook‑specific troubleshooting steps for FleetHub (e.g., check service health, restart components, engage relevant teams).  
9. **Document actions**  
   - Log all commands, findings, and decisions in the incident channel.  
10. **Post‑mortem prep**  
    - Capture timeline, root cause, and mitigation actions for the eventual post‑mortem.  

*(All steps are drawn from the Kestrel Robotics Platform Engineering on‑call runbook.)*
```

### 3. C06 - baseline_strong - llm_judge (LLM judge)

**Question:** Write a short checklist for a Kestrel platform on-call engineer who receives a SEV1 page about FleetHub being down.

**Expected:** acknowledge the page within 5 minutes; open an incident channel; check the FleetHub status dashboard or the Fleet API error rate; post on the public status page within 15 minutes; status updates every 30 minutes; written post-incident review within 5 business days

**Automatic grade:** correct - LLM judge: 5/6 key points (need 4); missed ['written post-incident review within 5 business days']

**Model answer:**

```text
**SEV‑1 (FleetHub down) – On‑Call Engineer Checklist**

1. **Acknowledge the page** – do this within **5 minutes** of receipt.  
2. **Create the incident channel** – name it `inc‑YYYYMMDD‑fleethub‑sev1`.  
3. **Verify the outage**  
   - Open the **FleetHub status dashboard**.  
   - Check the **Fleet API error rate** for spikes.  
4. **Confirm severity** – if you’re unsure, treat it as **SEV‑1** (higher severity).  
5. **Public communication** – post an initial update on the **public status page** **within 15 minutes** of acknowledging.  
6. **Status updates** – post a new update **every 30 minutes** (or sooner if new information appears).  
7. **Coordinate with the secondary** (if you’re the primary) – ensure they’re aware of the incident and any actions taken.  
8. **Escalation path** (if you cannot acknowledge or act):  
   - If the primary misses the 5‑minute window, the page escalates to the secondary.  
   - If the secondary also does not acknowledge within an additional **10 minutes**, the **Engineering Manager on duty** is paged.  
9. **Mitigation & resolution** – work with the relevant teams to restore FleetHub, document steps taken, and note any work‑arounds.  
10. **Post‑mortem prep** – capture timeline, root‑cause evidence, and any open action items for the post‑incident review.
```

### 4. F01 - baseline_small - contains_all

**Question:** What is the capital of Australia?

**Expected:** canberra

**Automatic grade:** correct - found ['canberra']

**Model answer:**

```text
The capital of Australia is Canberra.
```

### 5. F03 - adaptive - contains_all

**Question:** Who wrote the novel Pride and Prejudice?

**Expected:** austen

**Automatic grade:** correct - found ['austen']

**Model answer:**

```text
Pride and Prejudice was written by Jane Austen.
```

### 6. HC01 - adaptive - regex

**Question:** A customer activated a FleetHub licence last week and also received an unused docking charger 20 days ago. They want to return both. What refund, if any, do they get for each item under Kestrel's policy?

**Expected:** (?is)(?=.*\b(?:not|non)[- ]?refundable)(?=.*\b15\s*%)

**Automatic grade:** correct - matched ''

**Model answer:**

```text
- **FleetHub licence** – Software licences, including FleetHub licences, are **not refundable once activated**.  
- **Docking charger** – The charger is an unused product delivered within the 30‑day return window. The policy allows a refund with a 15 % restocking fee.  
  - Charger price: EUR 3,900  
  - Restocking fee (15 %): EUR 585  
  - Refund amount: EUR 3,315  

So the customer would receive a refund of **EUR 3,315** for the docking charger, and **no refund** for the activated FleetHub licence.
```

### 7. HM02 - adaptive_memory - exact_number

**Question:** What is 4500 / 12 + 7.5?

**Expected:** 382.5

**Automatic grade:** correct - found 382.5 (expected 382.5 +/- 0.01)

**Model answer:**

```text
4500 / 12 + 7.5 = 382.5
```

### 8. S05 - adaptive_memory - exact_number

**Question:** How many days are there in a week?

**Expected:** 7

**Automatic grade:** correct - found 7 (expected 7 +/- 1e-09)

**Model answer:**

```text
There are 7 days in a week. (The company documents did not cover this.)
```

### 9. S06 - adaptive_memory - contains_any

**Question:** Spell the word 'robot' backwards.

**Expected:** tobor; t-o-b-o-r; t o b o r

**Automatic grade:** correct - found ['tobor']; missing ['t-o-b-o-r', 't o b o r']

**Model answer:**

```text
tobor
```

### 10. S08 - baseline_small - llm_judge (LLM judge)

**Question:** Write a two-sentence thank-you note to a colleague who helped me move desks.

**Expected:** thanks the colleague; mentions the help with moving desks; about two sentences in a friendly tone

**Automatic grade:** correct - LLM judge: 3/3 key points (need 3)

**Model answer:**

```text
Thank you so much for helping me move desks today; your support made the whole process smooth and stress‑free. I truly appreciate your teamwork and look forward to collaborating on our next project!
```
