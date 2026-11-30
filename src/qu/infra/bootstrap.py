"""IaC applier: reads the declarative definitions in infra/schemas/* and idempotently creates DynamoDB tables and the OpenSearch (kNN) index.

Environment-agnostic: talks to whatever `storage.backend` points at (locally: dynamodb-local + docker opensearch).
`qu infra up`. Existing tables / indices are only checked, never modified.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml

from qu.config import PROJECT_ROOT, Settings
from qu.storage.clients import dynamodb_client, opensearch_client

log = logging.getLogger(__name__)
SCHEMA_DIR = PROJECT_ROOT / "infra" / "schemas"


def _render(path: Path, **vars) -> dict:
    text = path.read_text()
    for k, v in vars.items():
        text = text.replace(f'"${{{k}}}"', json.dumps(v)).replace(f"${{{k}}}", str(v))
    return json.loads(text)


# ---------------- DynamoDB ----------------
def ensure_dynamodb_tables(s: Settings) -> list[str]:
    spec = yaml.safe_load((SCHEMA_DIR / "dynamodb_tables.yaml").read_text())
    client = dynamodb_client(s)
    existing = set(client.list_tables().get("TableNames", []))
    created = []
    for t in spec["tables"]:
        name = s.storage.table(t["name"])
        if name in existing:
            log.info("dynamodb table exists: %s", name)
            continue
        kwargs = {
            "TableName": name,
            "KeySchema": [{"AttributeName": k["name"], "KeyType": k["type"]} for k in t["key_schema"]],
            "AttributeDefinitions": [{"AttributeName": a["name"], "AttributeType": a["type"]}
                                     for a in t["attributes"]],
            "BillingMode": t.get("billing_mode", "PAY_PER_REQUEST"),
        }
        if gsis := t.get("global_secondary_indexes"):
            kwargs["GlobalSecondaryIndexes"] = [
                {
                    "IndexName": g["name"],
                    "KeySchema": [{"AttributeName": k["name"], "KeyType": k["type"]} for k in g["key_schema"]],
                    "Projection": {"ProjectionType": g.get("projection", "ALL")},
                }
                for g in gsis
            ]
        client.create_table(**kwargs)
        client.get_waiter("table_exists").wait(TableName=name)
        if ttl := t.get("ttl_attribute"):
            client.update_time_to_live(
                TableName=name, TimeToLiveSpecification={"Enabled": True, "AttributeName": ttl}
            )
        log.info("created dynamodb table: %s", name)
        created.append(name)
    return created


# ---------------- OpenSearch ----------------
def ensure_opensearch(s: Settings, recreate: bool = False) -> None:
    os_ = opensearch_client(s)
    idx = s.storage.taxonomy_index
    body = _render(SCHEMA_DIR / "opensearch_taxonomy_index.json", EMBEDDING_DIM=s.embedding.dim)
    if recreate and os_.indices.exists(index=idx):
        os_.indices.delete(index=idx)
    if not os_.indices.exists(index=idx):
        os_.indices.create(index=idx, body=body)
        log.info("created opensearch index: %s", idx)


def up(s: Settings, recreate_index: bool = False) -> None:
    ensure_dynamodb_tables(s)
    ensure_opensearch(s, recreate=recreate_index)


def down(s: Settings) -> None:
    """Deletes every table and the index. Local backend only, so it can never wipe a shared environment."""
    if s.storage.backend != "local":
        raise RuntimeError(f"infra down is local-only (storage.backend={s.storage.backend!r})")
    client = dynamodb_client(s)
    spec = yaml.safe_load((SCHEMA_DIR / "dynamodb_tables.yaml").read_text())
    for t in spec["tables"]:
        name = s.storage.table(t["name"])
        try:
            client.delete_table(TableName=name)
        except client.exceptions.ResourceNotFoundException:
            pass
    os_ = opensearch_client(s)
    if os_.indices.exists(index=s.storage.taxonomy_index):
        os_.indices.delete(index=s.storage.taxonomy_index)
