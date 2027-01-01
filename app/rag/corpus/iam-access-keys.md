---
title: Rotating and deactivating access keys
publisher: AWS
url: https://docs.aws.amazon.com/IAM/latest/UserGuide/Using_RotateAccessKey.html
checks: [iam_old_access_key]
---
## Why old access keys are risky
Access keys are long-term credentials. They stay valid until someone deactivates or deletes them, so the longer a key exists the more chances it has had to leak through source code, logs or old machines. Security Hub checks that IAM users' access keys are rotated every 90 days or less.

## Rotating a key safely
Create a second access key while the first is still active, because each IAM user can have two access keys. Update every application to use the new key. Check the last used information of the old key to confirm that nothing still uses it, and wait several days if you are not sure.

## Deactivate before deleting
Deactivate the old key first instead of deleting it. A deactivated key no longer works for API calls but can be reactivated if an application breaks. Delete the key only after everything has kept working, because a deleted key cannot be recovered.

## Using temporary credentials instead
Workloads should use IAM roles, which provide temporary credentials that expire on their own and do not need to be rotated. Use access keys only where a role is not possible.
