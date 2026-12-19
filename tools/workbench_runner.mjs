/* Optional line-oriented client of a separate, unmodified Build Order Workbench checkout.
 * None of its code or data is distributed by the static AI package. Execute via Bun.
 */
import { createInterface } from 'node:readline'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const checkout = resolve(process.argv[2])
const part = (module) => import(pathToFileURL(resolve(checkout, 'src', module+'.ts')).href)
const [dsl, selectors, shared, engine] = await Promise.all(
    ['dsl', 'node_selectors', 'sim_shared', 'sim'].map(part)
)
const game = await Bun.file(resolve(checkout, 'data', 'aoe2-game.json')).json()
shared.normalizeGame(game)
const symbols = dsl.createParseBuildOrderDslOptions({
    symbols: dsl.createDslValidationSymbols(game),
    settingDslByName: dsl.createSettingDslByName(game),
    rulesetDslByName: dsl.createRulesetDslByName(game),
    selectorAliases: selectors.createDslSelectorAliases(game.resources),
    civDslByName: dsl.createCivDslByName(game),
    baseDslLines: dsl.createActionDslLines(game)
})

function replay(request) {
    const build = dsl.parseBuildOrderDsl(request.orders, symbols)
    const world = engine.runSimulation(game, build, {
        evaluationTime: request.until, captureEventLog: true, strict: true, debtFloor: 0
    })
    // The textual activity summary covers intervals and can describe the instant
    // just before a completion. Events include changes exactly on a scan boundary.
    const last = {}
    for (const e of world.eventLogs) last[e.entityId] = e.to
    return {
        stock: world.resourcesAtEvaluation, counts: world.entitiesByType, tasks: last,
        idle: world.tcIdleTime, lost: world.totalVillagerIdleTime, gathered: world.totalGathered,
        debt: world.maxDebt, checks: world.scores.map(s => s.value), completed: world.completedActions,
        warnings: world.violations, events: request.full ? world.eventLogs : undefined,
        commands: request.full ? world.commandResults : undefined
    }
}
const input = createInterface({ input: process.stdin, crlfDelay: Infinity })
for await (const line of input) {
    try {
        process.stdout.write(JSON.stringify(replay(JSON.parse(line)))+'\n')
    } catch (error) {
        process.stdout.write(JSON.stringify({error: String(error)})+'\n')
    }
}
