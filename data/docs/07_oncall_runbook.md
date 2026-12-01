# Kestrel Robotics On-Call Runbook (Platform Engineering)

Version 1.7, last reviewed 8 October 2025. Owner: Lukas Hoffmann, Engineering Manager, Platform.

## Rotation

The platform on-call rotation is weekly. A shift starts on Monday at 09:00 CET and ends the following Monday at
09:00 CET. There is always one primary and one secondary on-call engineer. The rotation includes 9 engineers, so
each engineer is primary roughly once every 9 weeks.

Swaps are allowed if both engineers agree and the swap is recorded in the paging tool at least 24 hours before
the shift starts.

## Compensation

The on-call stipend is EUR 250 per week for the primary and EUR 125 per week for the secondary. Time spent working
on incidents outside working hours is compensated at 1.5 times the hourly rate, or as time off in lieu.

## Severity levels and response times

| Severity | Meaning | Acknowledge within | Status update every |
|----------|---------|--------------------|---------------------|
| SEV1 | Customer robots stopped or FleetHub down for many customers | 5 minutes | 30 minutes |
| SEV2 | Major feature broken or one large customer affected | 15 minutes | 60 minutes |
| SEV3 | Minor issue with a workaround | next business day | daily |

If the primary does not acknowledge a SEV1 or SEV2 page within the target, the page escalates to the secondary.
If the secondary does not acknowledge within another 10 minutes, it escalates to the Engineering Manager on duty.

## First steps for any page

1. Acknowledge the page in the paging tool.
2. Open an incident channel named inc-YYYYMMDD-short-name.
3. Check the FleetHub status dashboard and the Fleet API error rate.
4. Decide the severity. When unsure, choose the higher severity.
5. For SEV1, post on the public status page within 15 minutes of acknowledging.

## Common incidents

- Fleet API returning many 429 errors: check whether one customer exceeded its quota; see the internal API rate
  limits document. Do not raise limits during an incident without approval from the Engineering Manager.
- Telemetry ingestion lag above 5 minutes: restart the ingestion workers one at a time.
- Scout robots stuck at chargers: check the charger firmware version; version 2.8.1 has a known docking bug.

## After the incident

Every SEV1 and SEV2 needs a written post-incident review within 5 business days. Reviews are blameless and must list
at least one follow-up action with an owner and a due date.

## Handover

At the end of a shift, the outgoing primary writes a handover note covering open incidents, pending follow-ups and
noisy alerts. The handover call takes place on Monday at 09:15 CET.
