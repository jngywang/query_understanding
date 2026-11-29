output "dynamodb_tables" {
  value = [aws_dynamodb_table.top_cvr.name, aws_dynamodb_table.query_cache.name]
}

output "opensearch_url" {
  description = "Put into configs/aws.yaml storage.opensearch_url"
  value       = "https://${aws_opensearch_domain.search.endpoint}"
}

output "gpu_instance_profile" {
  description = "Pass to `aws ec2 run-instances --iam-instance-profile Name=...` when launching the g5"
  value       = aws_iam_instance_profile.gpu.name
}
