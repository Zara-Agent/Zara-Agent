#!/bin/bash
# Deploy phase 1 (pii + test_pii) to remote.
# This script is meant to be piped to `bash -s` over ssh.
set -e

INIT_B64="$(cat /tmp/zara_init.b64)"
PII_B64="$(cat /tmp/zara_pii.b64)"
TEST_B64="$(cat /tmp/zara_test.b64)"

mkdir -p ~/memory_layer ~/tests

echo "$INIT_B64" | base64 -d > ~/memory_layer/__init__.py
echo "$PII_B64"  | base64 -d > ~/memory_layer/pii.py
echo "$TEST_B64" | base64 -d > ~/tests/test_pii.py

echo "=== file sizes ==="
wc -c ~/memory_layer/__init__.py ~/memory_layer/pii.py ~/tests/test_pii.py

echo "=== running pii tests ==="
cd ~
python3 tests/test_pii.py
