# Outcome matrix 1: hand audit

Open `audit_sheet.csv` (Excel works). For each row, read the question, the expected answer and the model's answer,
then fill in:
- `your_verdict`: `right` or `wrong` (is the ANSWER actually right?)
- `your_note`: anything odd (optional)

Rows: 30 random rows (seed 2026) + every `needs_audit` row (rubric-graded high-risk answers, LLM-judged
final-1 cases).

**Rule: graders get fixed, answers never do.** If the grader disagrees with you, write the fix below; Claude then
changes the grader and re-grades the stored answers (no new model calls).

## Grader fixes

| date | grader | what was wrong | fix | rows that changed |
|------|--------|----------------|-----|-------------------|
