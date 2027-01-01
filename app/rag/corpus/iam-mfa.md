---
title: Requiring MFA for console users
publisher: AWS
url: https://docs.aws.amazon.com/IAM/latest/UserGuide/id_credentials_mfa_enable-overview.html
checks: [iam_user_no_mfa]
---
## Why passwords are not enough
Multi-factor authentication asks for a second proof of identity after the password. Without MFA, a stolen, reused or guessed password is enough to sign in to the AWS Management Console as that user.

## Choosing an MFA device
AWS recommends phishing-resistant MFA such as passkeys and security keys wherever possible. Authenticator apps that generate time-based codes are supported but give less protection against phishing. Each IAM user can register up to eight MFA devices, so a user can keep a spare.

## Rolling out MFA
Ask each user with a console password to register an MFA device. An IAM policy can deny actions until the user has signed in with MFA. If a user never signs in to the console, delete the console password instead of adding MFA.

## Prefer federation for people
People should normally sign in through an identity provider or IAM Identity Center and receive temporary credentials, rather than use an IAM user with a password.
