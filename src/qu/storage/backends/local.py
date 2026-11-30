"""Local backend: the docker-compose services (dynamodb-local, redis, opensearch with security disabled).

Local-only by design:
- DynamoDB always goes to `storage.dynamodb_endpoint`; with no endpoint we refuse to start rather than let boto3
  fall through to real AWS.
- Credentials are fixed dummies, never read from the environment, so real AWS keys on this machine are never used.
  dynamodb-local runs with -sharedDb, so the key value does not partition data.
- OpenSearch is plain HTTP with no auth.
"""

from __future__ import annotations

from functools import lru_cache

import boto3
import redis
from opensearchpy import OpenSearch

from qu.config import Settings

_DUMMY_KEY = "local"


def _boto_kwargs(s: Settings) -> dict:
    if not s.storage.dynamodb_endpoint:
        raise ValueError("local backend needs storage.dynamodb_endpoint (see configs/local.yaml)")
    return {
        "endpoint_url": s.storage.dynamodb_endpoint,
        "region_name": s.storage.aws_region,  # boto3 requires a region; dynamodb-local ignores it
        "aws_access_key_id": _DUMMY_KEY,
        "aws_secret_access_key": _DUMMY_KEY,
    }


def dynamodb_client(s: Settings):
    return boto3.client("dynamodb", **_boto_kwargs(s))


def dynamodb_resource(s: Settings):
    return boto3.resource("dynamodb", **_boto_kwargs(s))


@lru_cache(maxsize=4)
def _redis(url: str) -> redis.Redis:
    return redis.Redis.from_url(url, decode_responses=True)


def redis_client(s: Settings) -> redis.Redis:
    return _redis(s.storage.redis_url)


def opensearch_client(s: Settings) -> OpenSearch:
    return OpenSearch(hosts=[s.storage.opensearch_url], timeout=30, http_compress=True)
