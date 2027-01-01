---
title: Replacing full administrator policies with least privilege
publisher: AWS
url: https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html
checks: [iam_full_admin]
---
## Why full administrator access is risky
A policy that allows every action on every resource gives its holder complete control of the account. If that identity is compromised, the attacker can read data, delete resources and create new credentials. Least privilege means granting only the permissions needed for a task.

## Finding the permissions that are needed
IAM last accessed information shows which services and actions an identity has used, which helps to identify unnecessary permissions. IAM Access Analyzer can report unused access and can generate a policy from activity recorded by CloudTrail.

## Moving to a narrower policy
Attach the narrower policy, test the workload with it, and then detach the full administrator policy. Do not remove the last working administrator, and keep a tested emergency access path.

## Limiting remaining administrators
Where administrator access is unavoidable, grant it through a role that people assume for a short time with MFA. Permissions boundaries and service control policies set an upper limit on what an identity can do.
