# ---------------- IAM for the g5 box ----------------
# Attach the instance profile when launching the g5 (or later: aws ec2 associate-iam-instance-profile).
resource "aws_iam_role" "gpu" {
  name = "${local.prefix}gpu-role"
  assume_role_policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{ Effect = "Allow", Principal = { Service = "ec2.amazonaws.com" }, Action = "sts:AssumeRole" }]
  })
  tags = local.tags
}

resource "aws_iam_role_policy" "gpu_dynamo_s3" {
  role = aws_iam_role.gpu.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:BatchGetItem", "dynamodb:BatchWriteItem", "dynamodb:Query", "dynamodb:Scan", "dynamodb:DescribeTable"]
        Resource = [aws_dynamodb_table.top_cvr.arn, aws_dynamodb_table.query_cache.arn]
      },
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"]
        Resource = ["arn:aws:s3:::${var.artifact_bucket}", "arn:aws:s3:::${var.artifact_bucket}/*"]
      },
      {
        Effect   = "Allow"
        Action   = ["es:ESHttpGet", "es:ESHttpHead", "es:ESHttpPost", "es:ESHttpPut", "es:ESHttpDelete"]
        Resource = ["${aws_opensearch_domain.search.arn}/*"]
      }
    ]
  })
}

resource "aws_iam_instance_profile" "gpu" {
  name = "${local.prefix}gpu-profile"
  role = aws_iam_role.gpu.name
}
