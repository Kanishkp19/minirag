VEKTOROPS ENGINEERING & OPERATIONS HANDBOOK (v2026.4)
Effective Date: March 1, 2026
Owner: Platform & People Operations

SECTION 1: ENVIRONMENTS AND ACCESS CONTROL
VektorOps operates three isolated deployment environments: Sandbox, Staging, and Production. All engineers receive default read-write access to Sandbox on day one. Staging write access requires completing the internal Security Foundations quiz with a score of 90% or higher. Production access is strictly read-only by default; temporary write elevation ("break-glass access") must be requested via the #ops-access Slack channel, requires peer approval from an on-call Staff Engineer, and automatically expires after 4 hours.

API keys must never be stored in `.env` files committed to Git or shared in Slack DMs. All service secrets live in HashiCorp Vault under the `kv/vektorops/` namespace and rotate automatically every 30 days. Database snapshots from Production may never be copied into Sandbox; Staging receives anonymized nightly snapshots scrubbed of email addresses, phone numbers, and billing tokens.

SECTION 2: DEPLOYMENT WINDOWS AND CHANGE FREEZES
Standard production deployments are permitted Monday through Thursday between 09:00 and 16:30 UTC. Friday deployments are blocked unless accompanied by an approved Emergency Change Ticket signed by both the Engineering Manager and the VP of Infrastructure.

VektorOps enforces two mandatory annual change freezes:
1. Q3 Billing Migration Freeze: August 10 through August 18 (inclusive).
2. Year-End Peak Freeze: December 18 through January 4 (inclusive).

During a change freeze, only SEV-1 hotfixes may be deployed. Every production release requires automated canary analysis to run for at least 20 minutes at 5% traffic before promoting to 100%. If error rates exceed 0.4% or p99 latency increases by more than 120ms over the 7-day baseline, the deployment pipeline triggers an automatic rollback within 90 seconds.

SECTION 3: INCIDENT MANAGEMENT AND ESCALATION
Incidents are classified into three severity tiers based on customer impact:

- SEV-1 (Critical): Complete outage of core APIs, data loss, or confirmed security breach affecting more than 5% of active workspaces. Initial acknowledgment SLA is 5 minutes. Status page updates must be posted every 20 minutes. An Incident Commander (IC) and Communications Lead are mandatory.
- SEV-2 (Major): Degraded performance (>1,000ms API latency) or partial feature failure affecting 1%–5% of workspaces, or any failure in webhook delivery lasting over 15 minutes. Initial acknowledgment SLA is 15 minutes. Status page updates are required every 60 minutes.
- SEV-3 (Minor): Non-blocking UI bugs, internal tooling glitches, or single-tenant configuration issues with a documented workaround. Initial acknowledgment SLA is 4 business hours. No external status page post is required.

Blameless postmortems are mandatory for all SEV-1 and SEV-2 incidents. The first draft must be published in Notion within 48 hours of incident resolution, and all P0 remediation action items must be scheduled into the immediately following sprint. SEV-3 incidents do not require a formal postmortem unless three or more related SEV-3s occur within a rolling 14-day window, in which case they escalate to a mandatory combined review.

SECTION 4: REMOTE WORK, EQUIPMENT, AND TRAVEL STIPENDS
VektorOps is remote-first with hubs in Austin, Toronto, and Berlin. Full-time employees receive a one-time $1,800 USD home-office setup stipend upon joining, plus an annual $600 USD workspace refresh allowance starting on their first work anniversary. Unused annual refresh balances do not roll over to the next year.

For approved business travel, employees may expense up to $275 USD per night for hotels in Austin or Toronto, and up to €240 EUR per night in Berlin. Meal per diems are capped at $85 USD per day domestically and €75 EUR per day in Europe, excluding alcohol, which is only reimbursable during pre-approved team offsites with a manager present. Flights under 6 hours must be booked in Economy class; flights of 6 hours or longer qualify for Premium Economy, provided the fare is booked at least 14 days in advance. Any single expense over $1,500 USD requires pre-approval from Finance via Rippling before purchase.

SECTION 5: AI TOOLS AND DATA RETENTION
Approved AI coding assistants (Cursor Enterprise and Claude Team with Zero Data Retention enabled) may be used on all internal repositories except the `payments-ledger` and `kyc-vault` services, which are strictly off-limits to external LLM inference. Pasting raw customer PII, production logs containing session tokens, or unredacted security audit reports into any consumer AI web interface is a terminable offense.

Data retention policies follow strict lifecycle timers:
- Application request logs: retained for 45 days in hot storage, then purged.
- Audit and access logs (Vault, IAM, break-glass events): retained in immutable cold storage for 7 years.
