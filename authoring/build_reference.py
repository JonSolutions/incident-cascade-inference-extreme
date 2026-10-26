#!/usr/bin/env python3
import json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
from independent import recompute
for case,path in [('public',ROOT/'tests/public'),('hidden',ROOT/'tests/hidden')]:
    r=recompute(path)
    if case=='hidden':
        p=ROOT/'tests/golden/hidden_run.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(r,separators=(',',':'))+'\n')
    else:
        p=ROOT/'authoring/evidence/public-independent.json';p.write_text(json.dumps(r,separators=(',',':'))+'\n')
meta={'hidden_sha256':hashlib.sha256((ROOT/'tests/golden/hidden_run.json').read_bytes()).hexdigest(),
      'public_independent_sha256':hashlib.sha256((ROOT/'authoring/evidence/public-independent.json').read_bytes()).hexdigest()}
(ROOT/'authoring/provenance/reference-generation.json').write_text(json.dumps(meta,separators=(',',':'),sort_keys=True)+'\n')
print(meta)
