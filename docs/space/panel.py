"""Turn task rows into comparable groups for the opening experiment panel."""
import csv
import json
from pathlib import Path


def event_runs():
    with open('evidence/runs.csv') as source:
        runs = list(csv.DictReader(source))
    attempts = json.loads(Path('evidence/attempts.json').read_text())
    previous = None
    for run in runs:
        values = [float(run[key]) for key in ('tray', 'fixture', 'h1', 'h2', 'h3', 'h4')]
        weighted = (sum(values[:2]) + 1.5 * sum(values[2:])) / 8
        if run['overall']:
            assert abs(float(run['overall']) - weighted) <= 0.011
        else:
            run['overall'] = f'≈{weighted:.2f}'
        run['scores'] = values
        rows = attempts.get(run['run'], [])
        run['attempts'] = [rows[:-4], rows[-4:]]
        for entries, mean in zip(run['attempts'], values):
            if entries:
                assert len(entries) == 4
                assert abs(sum(float(row[-1]) for row in entries)/4 - mean) < 0.01
        if previous:
            run['previous'] = previous['run']
            run['delta'] = [round(a-b, 2) for a, b in zip(values, previous['scores'])]
        previous = run
    return runs


def planner_runs():
    modes = ['Rules', 'Qwen', 'Only if empty', 'Fallback', 'Superset',
             'Qwen + refine', 'Empty + refine', 'Fallback + refine', 'Superset + refine']
    results = []
    for name, prefix in [('v1_table', 'v1 · 8B'), ('v2_table_8b', 'v2 · 8B'),
                         ('v2_table_32b', 'v2 · 32B'), ('v3_table_p7', 'v3 · 8B p7')]:
        rows = []
        for line in Path('evidence', name + '.md').read_text().splitlines()[2:]:
            parts = [cell.strip() for cell in line.strip('|').split('|')]
            if parts[0] == '**ALL**':
                break
            rows.append(parts)
        for i, mode in enumerate(modes):
            groups = []
            for row in rows:
                hits, size = map(int, row[i+2].split('/'))
                assert 0 <= hits <= size == int(row[1])
                groups.append([row[0].replace('->', ' → '), hits, size])
            assert sum(g[1] for g in groups) == int(parts[i+2].split('/')[0])
            results.append(dict(label=prefix + ' · ' + mode, groups=groups))
    return results


def records():
    tasks = []
    for ref in ['5076e84', '6956e62']:
        tasks.append(dict(label=ref, episodes=json.loads(Path('evidence', ref+'.json').read_text())))
    return json.dumps(dict(event=event_runs(), plans=planner_runs(), motion=tasks)).replace('<', r'\u003c')
