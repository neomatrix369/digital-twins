"""Extract only the public fields from new scorer and scripted evaluator outputs."""
import json
from pathlib import Path
import sys

replay, earlier, later = map(Path, sys.argv[1:])
rows = json.loads((replay / 'scores.json').read_text())
assert len(rows) == len(set(row['name'] for row in rows)) == 198
keys = ['name', 'instruction', 'truth', 'rule', 'rule_plan', 'h-fallback',
        'h-fallback_plan', 'h-fallback_src', 'reply']
cases = [{key: row[key] for key in keys} for row in rows]
Path('evidence/cases.json').write_text(json.dumps(cases, indent=1))
for ref, directory in [('5076e84', earlier), ('6956e62', later)]:
    result = json.loads((directory / 'results.json').read_text())
    data = sorted(result['episodes'], key=lambda r: r['seed'])
    assert result['meta']['commit'].startswith(ref)
    assert [row['seed'] for row in data] == list(range(4))
    assert all(row['task'] == 'h14_bolt_standing_in_tray' and not row['error'] for row in data)
    Path('evidence', ref + '.json').write_text(json.dumps(data, indent=2))
