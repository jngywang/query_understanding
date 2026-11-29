variable "region" {
  type    = string
  default = "us-east-1"
}

variable "env" {
  type    = string
  default = "prod"
}

variable "artifact_bucket" {
  type        = string
  description = "S3 bucket for checkpoints / datasets"
  default     = "qu-artifacts"
}

variable "opensearch_instance_type" {
  type        = string
  description = "Data node type. t3.small.search (2 GiB) is enough for dev / small taxonomies; k-NN (HNSW) keeps vectors in memory, so move to r6g.large.search for production"
  default     = "t3.small.search"
}

variable "opensearch_instance_count" {
  type    = number
  default = 1 # index uses number_of_replicas=0; raise both for HA
}

variable "opensearch_volume_gb" {
  type    = number
  default = 20
}
