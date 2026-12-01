# Kestrel Internal API Rate Limits

Version 2.2, effective 1 May 2025. Owner: Platform Engineering (API lead: Mei Tanaka).

## Purpose

This document defines the request limits and quotas for Kestrel's internal and partner APIs. Limits protect FleetHub
and the telemetry pipeline from overload. All limits apply per API token unless stated otherwise.

## Fleet API

The Fleet API is used to create missions, read robot status and manage maps.

| Tier | Requests per minute | Burst | Daily quota |
|------|---------------------|-------|-------------|
| Standard | 600 | 100 | 200,000 requests |
| Partner | 1,200 | 200 | 500,000 requests |
| Internal services | 3,000 | 500 | no daily quota |

The maximum request body size is 2 MB. Map uploads use a separate endpoint with a 50 MB limit and a limit of
10 uploads per hour.

## Telemetry API

The Telemetry API returns historical sensor and status data.

- 120 requests per minute per token.
- A single query may cover at most 7 days of data.
- Responses are paginated with at most 5,000 records per page.
- Exports larger than 1 GB must use the asynchronous export job instead.

## What happens when a limit is exceeded

When a client exceeds a limit, the API returns HTTP 429 Too Many Requests with a Retry-After header in seconds.
Clients must wait at least the Retry-After time before retrying and should use exponential backoff starting at
1 second. Clients that ignore 429 responses for more than 10 minutes are blocked for 1 hour automatically.

Daily quotas reset at 00:00 UTC.

## Requesting higher limits

Teams and partners can request higher limits through the API portal. Requests are reviewed by the API lead within
3 business days. Temporary increases last at most 30 days.

## Authentication

Every request needs a bearer token issued by the API portal. Tokens expire after 90 days. Tokens must never be
committed to source code; leaked tokens are revoked immediately and the incident is reported following the IT
Security and Access Policy.

## Monitoring

Rate-limit metrics are shown on the API dashboard. An alert fires when any single token uses more than 90% of its
per-minute limit for 5 consecutive minutes, or when the overall 429 rate is above 2% for 10 minutes.

## Change history

- 1 May 2025: Partner tier raised from 900 to 1,200 requests per minute.
- 14 January 2025: Telemetry API maximum query window reduced from 14 days to 7 days.
