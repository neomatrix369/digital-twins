"""Build the static article and check its saved evidence."""
import json
import re
import sys
from pathlib import Path

import markdown
import panel


def read(name):
    return Path(name).read_text()


def totals(name):
    lines = read('evidence/' + name + '.md').splitlines()[2:]
    groups = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip('|').split('|')]
        counts = [int(cell.split('/')[0]) for cell in cells[1:]]
        if cells[0] == '**ALL**':
            assert counts == [sum(col) for col in zip(*groups)]
            return counts
        groups.append(counts)
    raise ValueError('No total row')


n, rules, alone, empty, fallback, _, _, _, selected, permissive = totals('v2_table_8b')
large = totals('v2_table_32b')[-2]
assert totals('v1_table')[1::7] == [112, 124]
assert (n, rules, alone, fallback, selected, permissive, large) == (198, 138, 93, 144, 152, 155, 146)
article = read('article.md')
assert f'{rules}/{n} → {selected}/{n}' in article
assert f'{rules/n:.1%} → {selected/n:.1%}' in article
assert f'+{100*(selected-rules)/n:.1f} percentage points' in article
cases = json.loads(read('evidence/cases.json'))
assert len(cases) == len({r['name'] for r in cases}) == n
counts = [sum(row[key] for row in cases) for key in ('rule', 'h-fallback')]
assert f'{counts[0]}/{n} to {counts[1]}/{n}' in article
motion = []
for ref in ('5076e84', '6956e62'):
    rows = json.loads(read('evidence/' + ref + '.json'))
    motion.append(sum(row['success'] for row in rows))
assert f'{motion[0]}/4 → {motion[1]}/4' in article

def html(source):
    return markdown.markdown(source, extensions=['tables', 'fenced_code'])

def disclosure(label, content):
    return f'<details><summary>{label}</summary>{content}</details>'

def bar(label, count):
    return (f'<div class="bar">{label}<i style="width:{100*count/n:.2f}%"></i>'
            f'<span>{count}/{n}</span></div>')

blocks = {}
blocks['chart'] = '<div class="box"><small>Exact plans · v2 · higher is better</small>' + ''.join(
    bar(name, value) for name, value in [('Rules', rules), ('8B alone', alone),
    ('32B fallback + refine', large), ('8B fallback + refine', selected)]) + '</div>'
blocks['flow'] = '<div class="flow">' + ''.join(
    f'<div><b>{title}</b>{text}</div>' for title, text in [
        ('See →', 'Locate the fixture and parts from the wrist.'),
        ('Plan →', 'Pair each target with a destination.'),
        ('Move →', 'Pick, carry and release the part.'),
        ('Review ↺', 'Check the grasp and placement. Retry if needed.')
    ]) + '</div>'
profiles = {
    'Emilija': {'LinkedIn': 'https://www.linkedin.com/in/emilija-tashevska',
                'GitHub': 'https://github.com/emilija-tashevska',
                'Hugging Face': 'https://huggingface.co/emilytashevska'},
    'Mani': {'LinkedIn': 'https://www.linkedin.com/in/mani-sarkar/',
             'GitHub': 'https://github.com/neomatrix369',
             'GitHub Pages': 'https://neomatrix369.github.io/',
             'Hugging Face': 'https://huggingface.co/neomatrix369',
             'X': 'https://x.com/theNeomatrix369'},
    'Salvina': {'LinkedIn': 'https://www.linkedin.com/in/salvina-z-1b111b210',
                'GitHub': 'https://github.com/SalZa2004',
                'Hugging Face': 'https://huggingface.co/SalZa2004'},
}
blocks['team'] = '<div class="people">'
for name, role in [('Emilija', 'Integration, submissions, holes, pockets and Qwen'),
                   ('Lily', 'Demo cleaning and simulated datasets'),
                   ('Mani', 'Digital twin, merges and feedback loop'),
                   ('Salvina', 'Cameras, inverse kinematics and Modal evaluations')]:
    portrait = ('<div class="initial" aria-hidden="true">L</div>' if name == 'Lily'
                else f'<img src="{name.lower()}.jpg" alt="Portrait of {name}">')
    socials = ''.join(
        f'<a href="{url}" aria-label="{name} on {site}">{site}</a>'
        for site, url in profiles.get(name, {}).items()
    )
    if socials:
        socials = f'<span class="socials">{socials}</span>'
    blocks['team'] += f'<figure>{portrait}<figcaption><b>{name}</b>{socials}{role}</figcaption></figure>'
blocks['team'] += '</div>'
blocks['cost'] = disclosure('Modal runtime and cost breakdown', html("""
Model loading took 12 seconds for 8B and 47 seconds for 32B. Each model answered once per scene using greedy decoding, capped at 160 new tokens. Hardware differed.

The team recorded $1.86 for planner evaluation and $0.46 for smoke tests, **$2.32** through v2. This covers multiple experiments. We could not isolate the selected variant’s cost or verify that subtotal in the available Modal billing history. [Run notes](https://github.com/neomatrix369/digital-twins/blob/0d7e221fd090577da3b49d92df5ec2a7e4132f06/training/vlm/RESULTS.md)
"""))
blocks['explorer'] = f"""
<div class="box" id="controls" hidden>
<label for="scene">Scene and seed</label>
<select id="scene"></select>
<div class="controls"><button data-mode="rule">Rules</button>
<button data-mode="h-fallback">8B fallback + refinement</button>
<button id="miss">Next miss →</button></div>
<output aria-live="polite"></output>
<div id="verdict" aria-live="polite"><strong></strong><p class="instruction"></p>
<small>Reference</small><p class="reference"></p><small>Recorded plan</small><p class="plan"></p>
<details><summary>Raw Qwen reply before checks</summary><pre></pre></details></div>
</div><p><a href="evidence/cases.json" target="_blank" rel="noopener">All replay records</a></p>"""
cards = [
    ('Saturday · first script', '4/4 vs 0/4', 'The arm cleared the tray task every time. On the fixture it held still. We had to teach it where to go.', 'start', 'Run #124'),
    ('Saturday · goal planning', f'{rules} → {selected}', f'Correct plans across {n} scenes. We kept the rules and let Qwen help when the goal photo disagreed.', 'compare', 'v2 tables'),
    ('28–29 Nov 2026 · points', '13 → 54 → 79', 'Sat · Tray skills, then whole-table planning. Sun · We restored the standing-bolt skill after a regression.', 'scores', 'Runs #124, #179, #353 · rounded'),
    ('Sunday · run #407', '79.40 points', 'Our best recorded simulation score. Physical placement remains open. Next we would test another wrist view on fresh seeds.', 'finish', 'Team log · slide 8')
]
blocks['cards'] = '<div class="cards">' + ''.join(
    f'<a class="card" href="#{anchor}"><small>{tag}</small><strong>{stat}</strong><p>{body}</p><small>{credit} ↗</small></a>'
    for tag, stat, body, anchor, credit in cards) + '</div><dialog><div></div><form method="dialog"><button>Back to cards</button></form></dialog>'

intro, *sections = article.split('\n## ')
title, question, answer, result, caveat, links = intro.strip().split('\n\n')
ids = ['scores','start','method','compare','scene-section','finish','cards','reproduce','team','credits']
assert len(sections) == len(ids)
ids.insert(0, ids.pop(6))
sections.insert(0, sections.pop(6))
page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title[2:]} · Digital Twins at Reality Check</title>
<link rel="stylesheet" href="style.css"></head>
<body id="top"><nav aria-label="Article"><div><a href="#top">DIGITAL TWINS ↑</a>
<a href="#scores">Runs</a><a href="#compare">Results</a><a href="#scene-section">Replay</a>
<a href="#cards">Cards</a><a href="#reproduce">Reproduce</a><a href="#team">Team</a></div></nav>
<div class="hero"><header><div>
<div class="label"><a href="https://www.aiengine.build/reality-check-hack">AI Engine / Reality Check</a> · London 2026 · <a href="https://luma.com/aiengine-r88j?tk=zm90O5">Luma</a></div>
<h1>Bolt <span>Logic</span></h1><p class="question">{question}</p>{html(answer)}<div class="finding">{html(result)}{html(caveat)}</div>{html(links)}
</div>{read("panel.html")}</header></div><main>"""
for anchor, section in zip(ids, sections):
    body = html('## ' + section)
    if anchor in ('cards', 'team'):
        body = re.sub(r'<p>.*?</p>', '', body, count=1)
    for key, block in blocks.items():
        body = body.replace('<!-- ' + key + ' -->', block)
    if anchor == 'method':
        body = body.replace('</h2>', '</h2><figure><img src="arm.jpg" alt="Robot gripper above the blue fixture and a loose bolt"><figcaption>MuJoCo · left camera · h01 / seed 0</figcaption></figure>')
    if anchor == 'scores':
        for run in panel.event_runs():
            assert f"<td>#{run['run']}</td>\n<td>{run['overall']}</td>" in body
    if anchor == 'compare':
        start, history = body.split('<h3>Other approaches</h3>')
        history, later = history.split('<h3>When the gain disappeared</h3>')
        body = start + disclosure('Earlier trials, variants and costs', history) + '<h3>When the gain disappeared</h3>' + later
    if anchor == 'reproduce':
        start, build = body.split('<p><strong>Rebuild the scenes.')
        body = start + disclosure('Setup, replay and simulation commands', '<p><strong>Rebuild the scenes.' + build)
    body = body.replace('<h3>Evidence notes', '<h3 id="notes">Evidence notes')
    body = body.replace('<table>', '<div class="scroll" tabindex="0"><table>').replace('</table>', '</table></div>')
    page += f'<section id="{anchor}">{body}</section>'
page = page.replace('<a href="evidence/', '<a href="https://huggingface.co/spaces/digital-twins-rc/reality-check/blob/main/evidence/')
page = page.replace('<a href="https:', '<a target="_blank" rel="noopener noreferrer" href="https:')
assert '<!--' not in page
data = json.dumps(cases).replace('<', r'\u003c')
page += f'</main><script type="application/json" id="experiments">{panel.records()}</script><script src="panel.js"></script><script type="application/json" id="records">{data}</script><script src="interactive.js"></script></body></html>'
if '--check' in sys.argv:
    assert read('index.html') == page, 'Run python build.py'
else:
    Path('index.html').write_text(page)
