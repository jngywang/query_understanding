# ---------------- DynamoDB ----------------
resource "aws_dynamodb_table" "top_cvr" {
  name         = "${local.prefix}top_cvr"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "query_norm"
  attribute {
    name = "query_norm"
    type = "S"
  }
  point_in_time_recovery { enabled = true }
  tags = local.tags
}

resource "aws_dynamodb_table" "query_cache" {
  name         = "${local.prefix}query_cache"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "query_norm"
  attribute {
    name = "query_norm"
    type = "S"
  }
  ttl {
    attribute_name = "expire_at"
    enabled        = true
  }
  tags = local.tags
}
