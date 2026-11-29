"""Low-level client factories. Local/AWS differences live only in config (endpoint, credentials); business code is unaware of them."""

from __future__ import annotations

import os
from functools import lru_cache

import boto3
import redis
from opensearchpy import AWSV4SignerAuth, OpenSearch, RequestsHttpConnection

from qu.config import Settings


def _boto_kwargs(s: Settings) -> dict:
    kw = {"region_name": s.storage.aws_region}
    if s.storage.dynamodb_endpoint:
        # dynamodb-local accepts any credentials
        kw.update(
            endpoint_url=s.storage.dynamodb_endpoint,
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", "local"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", "local"),
        )
    return kw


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
    if s.storage.opensearch_aws_auth:
        # Managed Amazon OpenSearch Service: SigV4 with the ambient AWS creds (instance role on the g5)
        creds = boto3.Session().get_credentials()
        return OpenSearch(
            hosts=[s.storage.opensearch_url],
            http_auth=AWSV4SignerAuth(creds, s.storage.aws_region, "es"),
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            timeout=30,
            http_compress=True,
        )
    return OpenSearch(hosts=[s.storage.opensearch_url], timeout=30, http_compress=True)
