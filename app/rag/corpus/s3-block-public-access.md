---
title: Blocking public access to S3 buckets
publisher: AWS
url: https://docs.aws.amazon.com/AmazonS3/latest/userguide/configuring-block-public-access-bucket.html
checks: [s3_public_bucket, s3_object_acls_allowed]
---
## What the four settings do
S3 Block Public Access has four settings that work together. BlockPublicAcls rejects requests that would add a public ACL. IgnorePublicAcls makes S3 disregard public ACLs that already exist, without deleting them. BlockPublicPolicy rejects a new bucket policy that would grant public access. RestrictPublicBuckets limits a bucket that already has a public policy to AWS service principals and authorized users in the bucket owner's account.

## How account and bucket settings combine
Block Public Access can be set for a whole account and for a single bucket. When the two differ, S3 applies the most restrictive combination. Turning the settings on for the account therefore protects every bucket, even one whose own settings are off.

## Fixing a public bucket
Turn on all four Block Public Access settings for the bucket unless public access is a documented requirement. Existing bucket policies and ACLs are not rewritten, so turning the settings off again restores the earlier behaviour. New buckets have had all four settings enabled by default since April 2023, so a bucket without them was either created earlier or changed on purpose.

## Before you block access
Check whether a website or a download link depends on the bucket being public. Blocking public access stops anonymous requests immediately. A public website can keep working by serving a private bucket through Amazon CloudFront with origin access control.
