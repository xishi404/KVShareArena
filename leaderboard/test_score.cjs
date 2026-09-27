// Checks that the page's score reproduces the balanced leaderboard scores and ranking.
// Run: node leaderboard/test_score.cjs
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const ctx = {window: {}};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(__dirname, 'leaderboard_data.js'), 'utf8'), ctx);
const data = ctx.window.KVA_LEADERBOARD;
const S = require('./score.js');

let failures = 0;
function fail(msg) { failures += 1; console.error('FAIL:', msg); }

for (const m of data.methods) {
  const s = S.score(m, 0.5);
  if (m.group === 'reference') {
    if (s !== null) fail(`reference row ${m.key} received a score`);
    continue;
  }
  if (typeof m.score_balanced !== 'number') fail(`${m.key} has no reference score`);
  else if (Math.abs(s - m.score_balanced) > 1e-3) fail(`${m.key}: ${s} vs ${m.score_balanced}`);
}

{
  const got = S.ranked(data.methods, 0.5).map(m => m.key);
  const want = data.methods.filter(m => m.group !== 'reference')
    .sort((a, b) => b.score_balanced - a.score_balanced).map(m => m.key);
  if (got.join() !== want.join()) fail(`ranking ${got.join()} != ${want.join()}`);
}

for (const m of data.methods.filter(r => r.group === 'compression')) {
  if (typeof m.memory !== 'number') fail(`${m.key} has no memory value for the memory table`);
}

for (const preset of data.presets) {
  for (const m of data.methods.filter(r => r.group !== 'reference')) {
    const s = S.score(m, preset.w);
    if (!Number.isFinite(s)) fail(`${m.key} not scorable at w=${preset.w}`);
  }
}

if (failures) process.exit(1);
console.log(`PASS: ${data.methods.length} rows; balanced scores and rankings match the leaderboard data.`);
