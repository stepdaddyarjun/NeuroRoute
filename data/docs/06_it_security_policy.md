# Kestrel Robotics IT Security and Access Policy

Version 5.0, effective 15 January 2025. Owner: Marcus Oyelaran, Head of Information Security.

## Scope

This policy applies to all employees, contractors and interns who use Kestrel systems, laptops, accounts or data.
Breaking this policy can lead to disciplinary action.

## Passwords

Passwords must be at least 14 characters long. Passwords do not expire on a schedule, but must be changed
immediately if there is any sign they were exposed. Re-using a Kestrel password on any other website is forbidden.
Employees must use the company password manager, KeyVault, to store passwords.

## Multi-factor authentication

Multi-factor authentication (MFA) is mandatory for every Kestrel account, including email, source code hosting,
the VPN and FleetHub admin consoles. Hardware security keys are required for administrators and for anyone with
access to production systems. SMS codes are not accepted as a second factor.

## Devices

Company laptops must have full-disk encryption enabled and must lock automatically after 5 minutes of inactivity.
Security updates must be installed within 7 days of release. Personal devices may access email only through the
managed mobile app and may never store Restricted data.

Lost or stolen devices must be reported to the IT service desk within 1 hour.

## Access control

Access follows the principle of least privilege. Managers approve access requests in the access portal.
Access rights are reviewed every quarter by each team lead. Accounts of people who leave Kestrel are disabled
on their last working day, no later than 18:00 local time.

Production access for engineers is granted for a maximum of 8 hours per request through the just-in-time access
tool. Every production session is logged.

## Data classification

Kestrel uses 4 data classes:

1. Public: may be shared with anyone, for example published product brochures.
2. Internal: for employees only, for example this policy.
3. Confidential: limited to named teams, for example customer contracts and pricing agreements.
4. Restricted: the most sensitive data, for example source code signing keys, salary data and customer robot
   telemetry. Restricted data must never be copied to removable media.

## Security incidents

Any suspected security incident must be reported to security@kestrel-robotics.example within 1 hour of discovery.
The security on-call engineer acknowledges reports within 15 minutes, 24 hours a day. Phishing emails are reported
with the "Report phish" button in the mail client.

## Training

Every employee completes security awareness training within the first 14 days and then once every 12 months.
Engineers also complete secure coding training once per year. Phishing simulations are run every quarter.

## Exceptions

Exceptions to this policy need written approval from the Head of Information Security and are valid for at most
6 months.
