(() => {
  const data = JSON.parse(document.getElementById('experiments').textContent);
  const get = id => document.getElementById(id);
  const run = get('run');
  const historyGrid = get('history');
  const switches = document.querySelectorAll('[data-group]');
  const positions = { event: data.event.length - 1, plans: 16, motion: 1 };
  let group = 'event';
  let selected = 1;

  function eventView(record) {
    const wins = [Number(record.tray_wins), Number(record.fixture_wins)];
    const labels = ['Tray', 'Fixture', 'H1', 'H2', 'H3', 'H4'];
    const names = ['Bolt or washer to tray', 'Bolt and nut to fixture', 'Hidden 1', 'Hidden 2', 'Hidden 3', 'Hidden 4'];
    const tasks = [
      'Put the requested bolt or washer in the tray.',
      'Seat the smaller bolt in the M16 hole and the nut in the M30 pocket.',
      'Guess · Centre a washer over a hole.',
      'Guess · Stand a bolt on its head in the tray.',
      'Weak guess · Select a bolt and insert it into its matching hole.',
      'Weak guess · Place a washer over an upright bolt.'
    ];
    const precision = [record.tray_precision, record.fixture_precision];
    const tiles = record.scores.map((score, i) => {
      const delta = record.delta?.[i];
      const change = delta === undefined ? 'First recorded run' :
        (delta > 0 ? '+' : '') + delta.toFixed(2) + ' vs #' + record.previous;
      const result = wins[i] === undefined ? 'Mean only' : wins[i] + '/4 completed';
      const note = i < 2 ? (wins[i] ? 'Precision · ' + precision[i] : 'No completed attempt to measure.') :
        'Only the four-attempt mean was released. Completion and precision are unknown.';
      return {label: labels[i], value: score.toFixed(2), count: wins[i], size: 4,
        attempts: record.attempts[i], title: names[i] + ' · ' + result, body: tasks[i] + ' ' + score.toFixed(2) + ' pts · ' + change + '. ' + note};
    });
    return {number: record.overall, rate: (wins[0]+wins[1]) + '/8 public passes · ' + (wins[0]+wins[1])*12.5 + '%',
      caption: 'Weighted points · higher is better', tiles,
      key: '✓ All 4   ◐ Some   × None   – Mean only', anchor: 'scores'};
  }

  function planView(record) {
    const hits = record.groups.reduce((sum, row) => sum + row[1], 0);
    const total = record.groups.reduce((sum, row) => sum + row[2], 0);
    const tiles = record.groups.map(([name, count, size], i) => ({
      label: String(i + 1).padStart(2, '0'), value: count + '/' + size, count, size,
      title: name + ' · ' + (100*count/size).toFixed(1) + '% correct',
      body: count + ' exact plans, ' + (size-count) + ' misses. This test ends before movement.'
    }));
    return {number: hits + '/' + total, rate:(100*hits/total).toFixed(1) + '% correct',
      caption:'Exact plans · select a task group', tiles, key:'✓ All correct   ◐ Some   × None', anchor:'compare'};
  }

  function motionView(record) {
    const hits = record.episodes.filter(row => row.success).length;
    const tiles = record.episodes.map(row => ({
      label: 'Seed ' + row.seed, value: row.score.toFixed(2), count: Number(row.success), size: 1,
      title: (row.success ? 'Passed' : 'Missed') + ' · ' + row.steps + ' steps',
      body: row.instruction + ' ' + (row.success ? 'Precision · ' + (row.quality*100).toFixed(1) + '%' :
        'The episode reached its step limit. Precision applies to completed holds.')
    }));
    return {number:hits + '/4', rate:25*hits + '% complete', caption:'Stand the bolt upright · points per seed',
      tiles, key:'✓ Completed   × Missed', anchor:'finish'};
  }

  function render() {
    const rows = data[group];
    positions[group] = run.selectedIndex;
    historyGrid.hidden = group !== 'event';
    Array.from(historyGrid.children).forEach((button, index) => {
      button.setAttribute('aria-pressed', index === positions.event);
    });
    const view = {event:eventView, plans:planView, motion:motionView}[group](rows[run.selectedIndex]);
    const focused = document.activeElement;
    get('prev').disabled = run.selectedIndex === 0;
    get('next').disabled = run.selectedIndex === rows.length-1;
    if ((focused === get('prev') || focused === get('next')) && focused.disabled) {
      run.focus();
    }
    get('unit').textContent = rows.length + (group === 'plans' ? ' variants' : group === 'motion' ? ' motion checks' : ' judged runs');
    for (const key of ['number','rate','caption','key']) get(key).textContent = view[key];
    get('guide').href = '#' + view.anchor;
    get('guide').textContent = group === 'event' ? 'Tasks, guesses and scoring ↓' : 'Read the results ↓';
    const grid = get('tiles');
    grid.replaceChildren();
    grid.dataset.type = group;
    function show(index) {
      selected = index;
      const tile = view.tiles[index];
      Array.from(grid.children).forEach((button, i) => button.setAttribute('aria-pressed', i === index));
      get('breakdown').querySelector('summary').textContent = tile.title;
      const detail = get('explain');
      detail.textContent = tile.body;
      if (tile.attempts?.length) {
        const attempts = document.createElement('details');
        const summary = document.createElement('summary');
        summary.textContent = 'Steps and precision by attempt';
        attempts.append(summary);
        tile.attempts.forEach(([status, steps, precision, limit, score], i) => {
          const line = document.createElement('div');
          line.textContent = (i+1) + '. ' + status + ' · ' + steps + ' steps · ' + score + ' pts · ' + precision;
          if (limit) line.textContent += ' (' + limit.replaceAll('_', ' ') + ')';
          attempts.append(line);
        });
        detail.append(attempts);
      }
    }
    view.tiles.forEach((tile,i) => {
      const button = document.createElement('button');
      const mark = tile.count === undefined ? '–' : tile.count === tile.size ? '✓' : tile.count ? '◐' : '×';
      button.dataset.mark = mark;
      button.setAttribute('aria-label', tile.title + ', ' + tile.value);
      for (const part of [mark, tile.label, tile.value]) {
        const line = document.createElement('span');
        line.textContent = part;
        button.append(line);
      }
      button.addEventListener('click', () => {
        show(i);
        get('breakdown').open = true;
      });
      grid.append(button);
    });
    show(Math.min(selected, view.tiles.length-1));
  }

  function choose(type) {
    group = type;
    selected = group === 'event' ? 1 : 0;
    switches.forEach(button => button.setAttribute('aria-pressed', button.dataset.group === group));
    run.replaceChildren();
    data[group].forEach(row => {
      const label = group === 'event' ? '#' + row.run + ' · ' + row.change : row.label;
      run.add(new Option(label));
    });
    run.selectedIndex = positions[group];
    render();
  }

  data.event.forEach((record, index) => {
    const button = document.createElement('button');
    const id = document.createElement('span');
    id.textContent = '#' + record.run;
    button.append(id, record.overall);
    button.title = record.change;
    button.setAttribute('aria-label', 'Run ' + record.run + ', ' + record.overall + ' points, ' + record.change);
    button.addEventListener('click', () => {
      run.selectedIndex = index;
      get('breakdown').open = true;
      render();
    });
    historyGrid.append(button);
  });

  switches.forEach(button => button.addEventListener('click', () => choose(button.dataset.group)));
  run.addEventListener('change', render);
  get('prev').onclick = () => { run.selectedIndex--; render(); };
  get('next').onclick = () => { run.selectedIndex++; render(); };
  choose('event');
  get('lab').hidden = false;
})();
