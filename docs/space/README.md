---
title: Bolt Logic
emoji: 🦾
colorFrom: blue
colorTo: red
sdk: static
app_file: index.html
short_description: Digital Twins at AI Engine’s Reality Check
---

# Bolt Logic

Digital Twins' field report from London. Edit article.md and the evidence records, then build with Python 3.12.

    python -m pip install Markdown==3.11.4
    python build.py
    python build.py --check

Open index.html in a browser. The site runs locally without an API. The builder regenerates all cards, checks totals against the archived development tables and embeds the replay records. Keep style.css, interactive.js, fonts and photos alongside index.html.

The planner tables are from neomatrix369/digital-twins at 0d7e221 (Apache 2.0, see LICENSE). The replay files are derived from the recapture described in the article. Run collect.py with the replay and episode directories after repeating both experiments. The original benchmark and replay remain distinct. Portraits and event scores come from the team's Digital Twins Reality Check presentation. The arm view is a simulation capture from h01, seed 0. Fonts include individual SIL Open Font Licenses. Photos are credited to the team.
