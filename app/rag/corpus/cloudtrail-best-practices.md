---
title: Keeping CloudTrail logging switched on
publisher: AWS
url: https://docs.aws.amazon.com/awscloudtrail/latest/userguide/best-practices-security.html
checks: [cloudtrail_not_logging]
---
## Use a multi-region trail
A multi-region trail records events in every AWS Region that is enabled in the account. A trail limited to one Region misses activity elsewhere, including activity in Regions nobody normally uses. The trail should record both read and write management events.

## What a stopped trail means
When logging is stopped, no new events are delivered to the trail's S3 bucket until logging is started again. Attackers stop trails to hide what they do, so find out who stopped it and why. Event history still shows recent management events and includes the StopLogging call.

## Restoring logging
Start logging on the existing trail and confirm that new log files arrive in its S3 bucket. Files delivered earlier are not affected. Events from the period when logging was stopped are not delivered to the trail afterwards.

## Protecting the trail
Turn on log file validation, which shows whether a log file was changed or deleted after delivery. Keep the logs in a dedicated bucket with restricted access. A service control policy that denies StopLogging and DeleteTrail prevents the trail from being switched off.
