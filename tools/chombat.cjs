// Load only the precompiled combat kernel. No UI, network or game access.
const path = require('node:path');
const root = path.resolve(process.argv[2]);
const { CombatSim } = require(path.join(root, 'sim/CombatSim.js'));
const { units } = require(path.join(root, 'data/units.js'));
const { GAME_DATA_PATCH } = require(path.join(root, 'data/patch_info.js'));
const { armies, budgets } = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const rows = [];
for (const budget of budgets) {
  for (const a of armies) for (const b of armies) {
    const config = key => {
      const u = units[key];
      const cost = u.food + u.wood + u.gold;
      if (!(cost > 0 && cost <= budget)) throw Error(key);
      return { age: '3', count: Math.floor(budget / cost), bonuses: [] };
    };
    const left = config(a), right = config(b);
    const sim = new CombatSim(units[a], units[b], left, right, {}, units);
    const { armyA, armyB, duration } = sim.run();
    const ratio = army => army.totalHp / army.initialTotalHp;
    const reward = ratio(armyA) - ratio(armyB);
    if (!Number.isFinite(reward) || Math.abs(reward) > 1 || duration >= 300)
      throw Error('invalid or timed out duel');
    rows.push({ budget, a, b, count_a: left.count, count_b: right.count,
      left_a: armyA.remaining, left_b: armyB.remaining, seconds: +duration.toFixed(2),
      reward: +reward.toFixed(8) });
  }
}
process.stdout.write(JSON.stringify({ patch: GAME_DATA_PATCH.update, rows }));
