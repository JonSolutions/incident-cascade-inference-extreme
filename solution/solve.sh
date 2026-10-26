#!/bin/sh
set -eu
mkdir -p /app/output
cp /solution/engine.py /app/output/engine.py
printf '%s\n' '{"op":"run","root":"/app/data/public","workers":1}' | python3 /app/output/engine.py > /tmp/incident-run.json
python3 - <<'PY'
import json
r=json.load(open('/tmp/incident-run.json'))
for k in ('clock','cascade','influence','mitigation','audit'):
    with open('/app/output/'+k+'.json','w') as f:
        json.dump(r[k],f,separators=(',',':'));f.write('\n')
PY
