const cases = JSON.parse(document.querySelector('#records').textContent);
const scene = document.querySelector('#scene');
const buttons = document.querySelectorAll('[data-mode]');
const verdict = document.querySelector('#verdict');
let mode = 'h-fallback';

function describePlan(plan) {
  return plan.map(pair => pair.join(' → ')).join(', ') || 'No goals';
}

function render() {
  const index = Number(scene.value);
  const record = cases[index];
  const correct = cases.filter(item => item[mode]).length;
  const percent = (100 * correct / cases.length).toFixed(1);
  const label = mode === 'rule' ? 'Rules' : '8B fallback + refinement';
  document.querySelector('output').textContent =
    label + ' · ' + correct + '/' + cases.length + ' correct (' + percent + '%)';
  buttons.forEach(button => button.setAttribute('aria-pressed', button.dataset.mode === mode));
  cases.forEach((item, i) => {
    scene.options[i].text = (item[mode] ? 'Pass' : 'Miss') + ' · ' + item.name;
  });
  verdict.classList.toggle('pass', record[mode]);
  verdict.querySelector('strong').textContent = record[mode] ? 'Exact match' : 'Miss';
  verdict.querySelector('.instruction').textContent = '“' + record.instruction + '”';
  verdict.querySelector('.reference').textContent = describePlan(record.truth);
  verdict.querySelector('.plan').textContent = describePlan(record[mode + '_plan']);
  verdict.querySelector('pre').textContent = record.reply;
  verdict.querySelector('details').hidden = mode === 'rule';
}

cases.forEach((item, index) => scene.add(new Option(item.name, index)));
scene.selectedIndex = Math.max(0, cases.findIndex(item =>
  item.name.startsWith('h18') && item['h-fallback'] && !item.rule));
scene.addEventListener('change', render);
buttons.forEach(button => button.addEventListener('click', () => {
  mode = button.dataset.mode;
  render();
}));
document.querySelector('#miss').addEventListener('click', () => {
  do {
    scene.selectedIndex = (scene.selectedIndex + 1) % cases.length;
  } while (cases[scene.selectedIndex][mode]);
  render();
});
render();
document.querySelector('#controls').hidden = false;

const modal = document.querySelector('dialog');
document.querySelectorAll('.cards a').forEach(link => {
  link.addEventListener('click', event => {
    if (!modal.showModal) return;
    event.preventDefault();
    const card = document.createElement('div');
    card.className = 'card';
    card.innerHTML = link.innerHTML;
    card.lastElementChild.textContent = card.lastElementChild.textContent.replace(' ↗', '');
    modal.firstElementChild.replaceWith(card);
    modal.setAttribute('aria-label', card.querySelector('small').textContent + ' · ' + card.querySelector('strong').textContent);
    modal.showModal();
  });
});
