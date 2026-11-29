# AWS-side IaC. Terraform reads every *.tf in this directory as one config; files are split by service:
#   main.tf        provider, S3 state backend, shared locals
#   dynamodb.tf    tables (kept in sync with infra/schemas/dynamodb_tables.yaml)
#   opensearch.tf  managed OpenSearch domain
#   iam.tf         role + instance profile the g5 box runs under
#   variables.tf / outputs.tf
# The g5 itself is launched manually and set up with infra/scripts/setup_aws.sh (see README).
#
# Applied by CI (.github/workflows/terraform.yml) on every merge to main. Manual run, from any machine with AWS creds:
#   cd infra/terraform && terraform init && terraform apply
# Locally we use `qu infra up` against dynamodb-local instead, so terraform need not be installed.

terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.70" }
  }
  # Bucket is created once by hand (README "One-time AWS setup"); bucket names are global, change if taken.
  backend "s3" {
    bucket = "qu-tfstate"
    key    = "prod/terraform.tfstate"
    region = "us-east-1"
  }
}

provider "aws" {
  region = var.region
}

locals {
  prefix = "qu-${var.env}-"
  tags   = { project = "query-understanding", env = var.env }
}
