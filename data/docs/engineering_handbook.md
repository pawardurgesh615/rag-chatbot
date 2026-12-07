# Engineering Handbook

## Code review
Every pull request needs at least one approving review from a teammate before merging. Pull requests should stay under 400 changed lines; larger changes must be split. Reviewers aim to respond within one business day.

## Deployments
Production deployments happen through the CI pipeline only, never from a laptop. Deploys are frozen every Friday after 14:00 and during the last week of December. Every release must have a documented rollback plan.

## On-call
On-call rotations last one week and are shared among all backend engineers. The on-call engineer receives a 300 dollar stipend per rotation plus one compensatory day off. Pages must be acknowledged within 10 minutes.

## Incident response
For severity 1 incidents, open the incident channel immediately and assign an incident commander. A blameless postmortem is written within five business days of resolution.

## Testing standards
New features require unit tests, and the main branch must keep line coverage above 80 percent. Flaky tests are quarantined within 48 hours and fixed within two weeks.
