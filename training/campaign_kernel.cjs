// Sample the real combat engine at its history resolution. Each row records
// the outgoing damage of a single surviving attacker at each timestamp.
const path = require('node:path');
const root = path.resolve(process.argv[2]);
const { CombatSim } = require(path.join(root, 'sim/CombatSim.js'));
const { units } = require(path.join(root, 'data/units.js'));
const { techs } = require(path.join(root, 'data/techs.js'));
const { GAME_DATA_PATCH } = require(path.join(root, 'data/patch_info.js'));
const names = ['knight', 'pikeman', 'crossbowman', 'elite_skirmisher'];
const upgrades = [null, 'pikeman', 'crossbow', 'elite_skirmisher'];
if (process.argv[3] === '--base') {
  names.push('spearman', 'archer', 'skirmisher');
  upgrades.push(null, null, null);
}
const cost = x => [x.food, x.wood, x.gold];
const roster = names.map((name, i) => {
  const u = units[name], t = techs[upgrades[i]];
  if (t && t.building !== u.building) throw Error(name);
  return { name, hp: u.hp, building: u.building, cost: cost(u), time: u.trainTime,
    upgrade: t ? cost(t) : [0,0,0], research: t ? t.time : 0 };
});
const contact = 4, events = {}, reference = [];
const config = { age: '3', count: 8, bonuses: [] };
for (const [a, left] of names.entries()) for (const [b, right] of names.entries()) {
  const run = (n, m) => new CombatSim(units[left], units[right], { ...config, count: n },
    { ...config, count: m }, {}, units).run().history;
  let history = run(8, 8);
  const benchmark = history.filter(t => t.time <= contact + 1e-6).at(-1);
  // Do not infer per-attacker damage from a final, health-capped volley.
  // Keep the original 8v8 result for the independent replay check.
  if (process.argv[3] === '--base' && (benchmark.hpA <= 0 || benchmark.hpB <= 0))
    history = run(benchmark.hpA <= 0 ? 12 : 8, benchmark.hpB <= 0 ? 12 : 8);
  let last = history[0];
  for (const tick of history.slice(1)) {
    if (tick.time > contact + 1e-6) break;
    if (last.hpB > tick.hpB) {
      const key = tick.time.toFixed(2);
      events[key] ??= names.map(() => names.map(() => 0));
      events[key][a][b] = (last.hpB - tick.hpB) / last.countA;
    }
    last = tick;
  }
  if (last.time < contact - 1e-6 || last.hpA <= 0 || last.hpB <= 0)
    throw Error('Calibration duel too short: ' + left + '/' + right);
  reference.push([a, b, benchmark.hpA, benchmark.hpB]);
}
process.stdout.write(JSON.stringify({ patch: GAME_DATA_PATCH.update, roster, contact, events, reference }));
