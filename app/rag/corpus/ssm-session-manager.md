---
title: Administering servers without open ports
publisher: AWS
url: https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager.html
checks: [sg_admin_port_open]
---
## Session Manager instead of SSH or RDP
AWS Systems Manager Session Manager gives shell access to managed nodes without opening inbound ports, running bastion hosts or managing SSH keys. Access is granted with IAM policies, so the inbound rules for port 22 and port 3389 can be removed.

## Auditing sessions
Session activity can be logged to Amazon S3 or CloudWatch Logs, and the API calls that start sessions are recorded by CloudTrail. This gives a record of who connected and when, which a shared SSH key cannot provide.
