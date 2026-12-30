#!/usr/bin/env bash
#
# ClinicalPulse - AWS Setup
#
# Provisions the AWS resources this project needs in production: an S3
# bucket for Parquet output, and a least-privilege IAM role/instance
# profile scoping EC2 access to just that bucket (no static credentials
# needed on the instance).
#
# Run once, from a machine with the AWS CLI installed and configured
# (`aws configure`) with permissions to create S3 buckets and IAM
# roles/policies. Safe to re-run: every step checks whether its resource
# already exists first.
#
# Usage:
#   S3_BUCKET_NAME=my-globally-unique-bucket-name ./setup_aws.sh
#
# Bucket names must be globally unique across all of AWS, not just your
# account — pick something specific, e.g. "clinicalpulse-trials-<your-name>".

set -euo pipefail

AWS_REGION="${AWS_REGION:-us-east-1}"
S3_BUCKET_NAME="${S3_BUCKET_NAME:?Set S3_BUCKET_NAME to a globally-unique bucket name, e.g. S3_BUCKET_NAME=clinicalpulse-trials-jdoe ./setup_aws.sh}"
IAM_ROLE_NAME="${IAM_ROLE_NAME:-clinicalpulse-ec2-role}"
IAM_POLICY_NAME="${IAM_POLICY_NAME:-clinicalpulse-s3-access}"
INSTANCE_PROFILE_NAME="${INSTANCE_PROFILE_NAME:-clinicalpulse-ec2-profile}"
ENV_FILE="${ENV_FILE:-.env}"

command -v aws >/dev/null || { echo "AWS CLI not found. Install it first: https://aws.amazon.com/cli/" >&2; exit 1; }

echo "=== Creating S3 bucket: ${S3_BUCKET_NAME} (${AWS_REGION}) ==="
if aws s3api head-bucket --bucket "$S3_BUCKET_NAME" 2>/dev/null; then
  echo "Bucket already exists, skipping creation."
else
  if [[ "$AWS_REGION" == "us-east-1" ]]; then
    aws s3api create-bucket --bucket "$S3_BUCKET_NAME" --region "$AWS_REGION"
  else
    aws s3api create-bucket --bucket "$S3_BUCKET_NAME" --region "$AWS_REGION" \
      --create-bucket-configuration LocationConstraint="$AWS_REGION"
  fi
fi

echo "=== Hardening bucket defaults (encryption + block public access) ==="
aws s3api put-bucket-encryption --bucket "$S3_BUCKET_NAME" --server-side-encryption-configuration '{
  "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]
}'
aws s3api put-public-access-block --bucket "$S3_BUCKET_NAME" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true

echo "=== Creating IAM policy: ${IAM_POLICY_NAME} (scoped to this bucket only) ==="
POLICY_DOCUMENT=$(cat <<EOF
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
      "Resource": "arn:aws:s3:::${S3_BUCKET_NAME}/*"
    },
    {
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::${S3_BUCKET_NAME}"
    }
  ]
}
EOF
)

POLICY_ARN=$(aws iam list-policies --scope Local --query "Policies[?PolicyName=='${IAM_POLICY_NAME}'].Arn | [0]" --output text)
if [[ -z "$POLICY_ARN" || "$POLICY_ARN" == "None" ]]; then
  POLICY_ARN=$(aws iam create-policy --policy-name "$IAM_POLICY_NAME" \
    --policy-document "$POLICY_DOCUMENT" --query "Policy.Arn" --output text)
  echo "Created policy: $POLICY_ARN"
else
  echo "Policy already exists ($POLICY_ARN), skipping creation."
fi

echo "=== Creating IAM role: ${IAM_ROLE_NAME} (trusted by EC2) ==="
TRUST_POLICY='{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": {"Service": "ec2.amazonaws.com"},
      "Action": "sts:AssumeRole"
    }
  ]
}'

if ! aws iam get-role --role-name "$IAM_ROLE_NAME" >/dev/null 2>&1; then
  aws iam create-role --role-name "$IAM_ROLE_NAME" --assume-role-policy-document "$TRUST_POLICY" >/dev/null
  echo "Created role: $IAM_ROLE_NAME"
else
  echo "Role already exists, skipping creation."
fi

aws iam attach-role-policy --role-name "$IAM_ROLE_NAME" --policy-arn "$POLICY_ARN"

echo "=== Creating instance profile: ${INSTANCE_PROFILE_NAME} ==="
if ! aws iam get-instance-profile --instance-profile-name "$INSTANCE_PROFILE_NAME" >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name "$INSTANCE_PROFILE_NAME" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$INSTANCE_PROFILE_NAME" --role-name "$IAM_ROLE_NAME"
  echo "Created instance profile: $INSTANCE_PROFILE_NAME"
else
  echo "Instance profile already exists, skipping creation."
fi

echo "=== Writing AWS_S3_BUCKET / AWS_REGION to ${ENV_FILE} ==="
if [[ -f "$ENV_FILE" ]] && grep -q "^AWS_S3_BUCKET=" "$ENV_FILE"; then
  sed -i.bak "s|^AWS_S3_BUCKET=.*|AWS_S3_BUCKET=${S3_BUCKET_NAME}|" "$ENV_FILE"
  sed -i.bak "s|^AWS_REGION=.*|AWS_REGION=${AWS_REGION}|" "$ENV_FILE"
  rm -f "${ENV_FILE}.bak"
else
  {
    echo ""
    echo "# --- AWS (written by setup_aws.sh) ---"
    echo "AWS_S3_BUCKET=${S3_BUCKET_NAME}"
    echo "AWS_REGION=${AWS_REGION}"
  } >> "$ENV_FILE"
fi

cat <<SUMMARY

=== Done ===
S3 bucket:        s3://${S3_BUCKET_NAME}
IAM role:         ${IAM_ROLE_NAME}
Instance profile: ${INSTANCE_PROFILE_NAME}
${ENV_FILE} updated with AWS_S3_BUCKET and AWS_REGION.

Next step — attach the instance profile to your EC2 instance so it can
read/write that bucket without any static credentials:

  aws ec2 associate-iam-instance-profile \\
    --instance-id <YOUR_INSTANCE_ID> \\
    --iam-instance-profile Name=${INSTANCE_PROFILE_NAME}

(Or select it under "IAM instance profile" when launching the instance.)
SUMMARY
