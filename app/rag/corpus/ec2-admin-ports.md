---
title: Restricting SSH and RDP in security groups
publisher: AWS
url: https://docs.aws.amazon.com/vpc/latest/userguide/vpc-security-groups.html
checks: [sg_admin_port_open]
---
## Why open administration ports are risky
An inbound rule with source 0.0.0.0/0 lets any IPv4 address reach the port, and ::/0 does the same for IPv6. Port 22 is used for SSH and port 3389 for RDP. Both give interactive control of a server, so exposing them to every address invites password guessing and attacks on the remote access software.

## Limiting the source
For ports 22 and 3389, authorize only a specific IP address or a small range of addresses, such as an office or VPN range. Delete the rule that allows every address once the narrower rule is in place and tested.

## How rule changes behave
Security groups contain allow rules only. A change applies automatically to every resource the group is attached to, usually after a short period. If several rules match, the most permissive one decides, so one rule open to the internet defeats a stricter rule for the same port.

## Wide port ranges
A rule that covers all ports also exposes port 22 and port 3389. Replace it with separate rules for the ports the application needs, because removing it closes every port it covered.
