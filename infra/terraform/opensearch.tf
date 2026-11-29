# ---------------- OpenSearch (managed) ----------------
# The kNN index mapping is created by infra/scripts/setup_aws.sh from infra/schemas/*.json.
# Public endpoint guarded by IAM: only SigV4-signed requests from the roles below are accepted.
data "aws_caller_identity" "current" {}

resource "aws_opensearch_domain" "search" {
  domain_name    = "${local.prefix}search"
  engine_version = "OpenSearch_2.17" # match docker-compose.yml image 2.17.x

  cluster_config {
    instance_type  = var.opensearch_instance_type
    instance_count = var.opensearch_instance_count
  }
  ebs_options {
    ebs_enabled = true
    volume_type = "gp3"
    volume_size = var.opensearch_volume_gb
  }
  encrypt_at_rest { enabled = true }
  node_to_node_encryption { enabled = true }
  domain_endpoint_options {
    enforce_https       = true
    tls_security_policy = "Policy-Min-TLS-1-2-2019-07"
  }

  access_policies = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { AWS = [aws_iam_role.gpu.arn] }
      Action    = "es:ESHttp*"
      Resource  = "arn:aws:es:${var.region}:${data.aws_caller_identity.current.account_id}:domain/${local.prefix}search/*"
    }]
  })
  tags = local.tags
}
