#!/bin/bash
# Create the OpenSearch kNN index on the managed Amazon OpenSearch Service domain,
# from infra/schemas/*.json. Run by hand after cloning the repo (see README "On g5"); safe to re-run:
#   bash infra/scripts/setup_aws.sh
# Values come from configs/base.yaml overridden by configs/aws.yaml (same as QU_ENV=aws).
# Needs: AWS CLI v2 + curl >= 7.75 (both on the DLAMI) and AWS creds allowed by the domain policy
# (the g5 instance role). No python, no docker.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"

# ---------- yq (pinned) to read the YAML configs ----------
YQ_VERSION="v4.44.3"
YQ="$REPO_DIR/.cache/yq-$YQ_VERSION"
if [ ! -x "$YQ" ]; then
  mkdir -p "$(dirname "$YQ")"
  case "$(uname -m)" in x86_64) arch=amd64 ;; aarch64|arm64) arch=arm64 ;; *) echo "unsupported arch"; exit 1 ;; esac
  curl -sfL -o "$YQ" "https://github.com/mikefarah/yq/releases/download/$YQ_VERSION/yq_linux_$arch"
  chmod +x "$YQ"
fi
cfg() {  # cfg <yq path>, e.g. cfg .embedding.dim
  "$YQ" eval-all '. as $i ireduce ({}; . * $i) | '"$1" configs/base.yaml configs/aws.yaml
}
OS_URL="$(cfg .storage.opensearch_url)"
REGION="$(cfg .storage.aws_region)"
INDEX="$(cfg .storage.taxonomy_index)"
EMBEDDING_DIM="$(cfg .embedding.dim)"
case "$OS_URL" in *REPLACE*) echo "set storage.opensearch_url in configs/aws.yaml (terraform output opensearch_url)"; exit 1 ;; esac
echo "opensearch=$OS_URL index=$INDEX dim=$EMBEDDING_DIM"

# ---------- SigV4-signed curl ----------
eval "$(aws configure export-credentials --format env)"   # instance role creds (or whatever the AWS CLI resolves)
os_curl() {
  local tok=()
  [ -n "${AWS_SESSION_TOKEN:-}" ] && tok=(-H "x-amz-security-token: $AWS_SESSION_TOKEN")
  curl -sS --fail-with-body --aws-sigv4 "aws:amz:$REGION:es" \
    --user "$AWS_ACCESS_KEY_ID:$AWS_SECRET_ACCESS_KEY" "${tok[@]}" "$@"
}

# ---------- render schemas ----------
# Replace placeholders: quoted "${X}" -> raw JSON value (a number), same as bootstrap._render.
render() {
  sed -e "s/\"\\\${EMBEDDING_DIM}\"/$EMBEDDING_DIM/g" "$1"
}
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
render infra/schemas/opensearch_taxonomy_index.json > "$TMP/index.json"

os_curl "$OS_URL/_cluster/health" >/dev/null   # fails early on bad URL / missing permissions

# Index: create only if missing (mappings can't be changed in place).
code="$(os_curl -o /dev/null -w '%{http_code}' -I "$OS_URL/$INDEX" || true)"
if [ "$code" = "200" ]; then
  echo "index exists: $INDEX"
else
  os_curl -X PUT "$OS_URL/$INDEX" -H 'Content-Type: application/json' --data-binary "@$TMP/index.json"
  echo; echo "created index: $INDEX"
fi
