"""Environment-specific connection details, one module per deployment target.

Each backend module exposes the same four factories, all taking `Settings`:
    dynamodb_client(s), dynamodb_resource(s), redis_client(s), opensearch_client(s)

`qu.storage.clients` picks the module named by `storage.backend` in config, so stores, bootstrap and
business code never import a backend directly.

To add a target (e.g. aws): write `backends/aws.py` with the four factories, add `configs/aws.yaml` with
`storage.backend: aws` plus its endpoints, and run with `QU_ENV=aws`. Nothing outside this folder and configs/ changes.

Available: local (docker-compose: dynamodb-local / redis / opensearch).
"""
