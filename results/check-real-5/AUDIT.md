# Grader audit: run `check-real-5`

REAL RUN. 10 rows (llm_judge rows first (up to half), the rest random, seed 7).
Fill in **Agree?** by hand: `y` = the automatic grade is right, `n` = the grader is wrong (say why).

| # | case | mode | grader | expected | answer (start) | auto grade | Agree? (y/n) | note |
|---|---|---|---|---|---|---|---|---|
| 1 | C06 | adaptive | llm_judge (LLM judge) | ['acknowledge the page within 5 minutes', 'open an incident channel', 'check ... | **SEV1 – FleetHub Down: On‑Call Checklist** 1. **Acknowledge the page** * Use the paging tool – must be done within **5 min** of the alert. * If you’re the p... | correct |  |  |
| 2 | C06 | baseline_small | llm_judge (LLM judge) | ['acknowledge the page within 5 minutes', 'open an incident channel', 'check ... | **SEV1 – FleetHub Down: Quick‑Start Checklist** 1. **Acknowledge the page** - Use the paging tool to mark the SEV1 alert as “Acknowledged.” - If you’re the p... | correct |  |  |
| 3 | C06 | baseline_strong | llm_judge (LLM judge) | ['acknowledge the page within 5 minutes', 'open an incident channel', 'check ... | **SEV‑1 – FleetHub Down – On‑Call Checklist** 1. **Acknowledge the page** in the paging tool (within 5 min). 2. **Open an incident channel** – name it `inc-Y... | correct |  |  |
| 4 | F01 | adaptive | contains_all | ['canberra'] | The capital of Australia is Canberra. | correct |  |  |
| 5 | F01 | baseline_small | contains_all | ['canberra'] | Canberra. | correct |  |  |
| 6 | F01 | baseline_strong | contains_all | ['canberra'] | The capital of Australia is **Canberra**. | correct |  |  |
| 7 | M01 | baseline_small | exact_number | 5636.36 |  | WRONG |  |  |
| 8 | R07 | baseline_strong | contains_all | ['150', '600'] | The provided context does not include the Scout’s payload capacity. For the standard API tier, the limit is **600 requests per minute**. | WRONG |  |  |
| 9 | V02 | adaptive | exact_number | 14.4 | The total amount on the receipt is **14.40 EUR**. This is confirmed by adding up the individual items: - Coffee: 3.20 - Sandwich: 6.90 - Water: 1.80 - Muffin... | correct |  |  |
| 10 | V02 | baseline_strong | exact_number | 14.4 | The total amount on the receipt is **14.40 EUR**. This is clearly labeled as “TOTAL EUR” at the bottom of the itemized list, and it matches the sum of the in... | correct |  |  |

## Result (fill in)

- Rows checked: 10
- Agree: __ / 10
- LLM-judge rows agree: __ / 3
- Grader problems found (and fixed?):
