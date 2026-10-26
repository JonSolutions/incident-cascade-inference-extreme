Build a deterministic incident-cascade inference engine from the heterogeneous reliability logs under `/app/data/public`. The authoritative model, request/response schemas, ordering rules, objectives, constraints, and tolerances are in `/app/SCHEMA.md`; the concrete public instance is defined by `/app/data/public/config.json` and `/app/data/public/fleet.json`.

Write these artifacts:

- `/app/output/engine.py`
- `/app/output/clock.json`
- `/app/output/cascade.json`
- `/app/output/influence.json`
- `/app/output/mitigation.json`
- `/app/output/audit.json`

`engine.py` is the only executable artifact collected for hidden request grading. It must be one self-contained Python file, read one request from stdin, and support every valid `run`, `clock`, `cascade`, `influence`, `mitigation`, and `audit` request from the schema. `run` must support `workers=1..4` with identical numerical values and output ordering.

Use the exact JSON key names, shapes, and ordering rules in `/app/SCHEMA.md`. Hidden cases change service count, timestamp encodings, event/window ordering, capture gaps, decay count, active kernel coordinates, sensitivity direction, remediation costs, failover structure, and degradation scenarios. Hard-coding public dimensions, service identities, event counts, or the public remediation set will fail.

You have 10800 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
