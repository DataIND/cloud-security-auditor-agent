---
title: Disabling ACLs with S3 Object Ownership
publisher: AWS
url: https://docs.aws.amazon.com/AmazonS3/latest/userguide/about-object-ownership.html
checks: [s3_public_bucket, s3_object_acls_allowed]
---
## Why ACLs should be disabled
Access control lists are an older way to share S3 buckets and objects. A public ACL can expose data even when the bucket policy is private. With the Object Ownership setting "Bucket owner enforced", ACLs are disabled and no longer affect permissions, so access is decided by policies alone.

## Moving away from ACLs
Before disabling ACLs, move any access they still grant into the bucket policy. After that, set Object Ownership to "Bucket owner enforced". The bucket owner then owns every object in the bucket and controls access with policies.
