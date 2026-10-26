#!/bin/sh
set -eu
umask 077
mkdir -p /logs/verifier /run/verifier-io /tmp/incident-agent
chmod 700 /logs/verifier /run/verifier-io /tests
printf '0' > /logs/verifier/reward.txt
printf '%s\n' '{"results":{"tool":{"name":"pytest"},"summary":{"tests":1,"passed":0,"failed":1,"pending":0,"skipped":0,"other":0,"start":0,"stop":0},"tests":[{"name":"verifier_startup","status":"failed","duration":0,"message":"Verifier did not produce a completed pytest report."}]}}' > /logs/verifier/ctrf.json
trap 'chmod 644 /logs/verifier/reward.txt /logs/verifier/ctrf.json' EXIT
for name in engine.py clock.json cascade.json influence.json mitigation.json audit.json; do
 p="/app/output/$name"; [ -f "$p" ] || exit 0; [ ! -L "$p" ] || exit 0; s=$(stat -c '%s' "$p") || exit 0; [ "$s" -le 16777216 ] || exit 0
done
rm -rf /opt/agent-submission /tmp/incident-agent
mkdir -p /opt/agent-submission /tmp/incident-agent
install -o root -g root -m 0444 /app/output/engine.py /opt/agent-submission/engine.py
chmod 0555 /opt/agent-submission
chown 10001:10001 /tmp/incident-agent; chmod 0700 /tmp/incident-agent
if pytest -q -p no:cacheprovider /tests/test_outputs.py --ctrf /logs/verifier/ctrf.json; then printf '1' > /logs/verifier/reward.txt; fi
