"""Bind a static PER machine to one military seat. Only constructed facts are sent to the machine."""
import numpy as np

from tools.generals import ALARM, RECALLED
from tools.per_program import MODE, PULSE, TARGET
from tools.per_vm import Machine
from training.campaign import PERIOD, STEP, STEPS
from training.field_eval import NUMBERS, POLICY, inject
from training.lines import IDLE, INDEX, THRESHOLDS
from training.lines_eval import OLD, command
from training.per_eval import setup
from training.sentry_check import production

START = 1200


class NativeSeat:
    def __init__(self, reader, memory):
        if memory not in (0, STEP):
            raise ValueError('only instant and one-pulse scripts are supported')
        self.reader, self.memory = reader, memory

    def start(self, seed, game, focus):
        n = game.n
        if game.players != 3 or np.any(focus % n != np.arange(n)):
            raise ValueError('the short-alarm comparison requires two opponents')
        self.vm = Machine(self.reader, n)
        self.focus = focus.copy()
        self.rows = np.arange(n)
        self.n = n
        rng = np.random.default_rng([seed, 173])
        self.slot = rng.random((n, 8)).argsort(axis=1)[:, :game.players]+1
        self.priority = rng.random((STEPS//PERIOD, game.players, n))
        own = self.slot[self.rows, focus//n]
        enemies = [self.slot[self.rows, (focus//n+i) % game.players] for i in range(1, game.players)]
        self.board = setup(n, own, enemies)
        self.last_scan = -1
        self.newest = np.zeros(n, int)
        self.threat = np.full(n, -1)
        self.seen = np.zeros((n, 9, IDLE), dtype=np.int32)
        self.different_target = self.different_order = self.scans = self.recalled = 0
        self.alerts = self.research = self.trained = self.sent = self.sampled = 0
        self.commands = []

    def observe(self, game, participants):
        """A count is visible for this contact only. The next contact replaces the previous one."""
        if game.turn % PERIOD or not PERIOD <= game.turn < STEPS:
            raise ValueError('expected a completed contact')
        selected = game.contacts[self.focus]
        if (selected == self.focus//self.n).any() or (selected < 0).any():
            raise ValueError('unexpected opponent')
        self.newest = self.slot[self.rows, selected]
        self.seen.fill(0)
        self.seen[self.rows, self.newest] = game.last_seen[self.focus]
        ranking = self.priority[game.turn//PERIOD-1]
        recent = np.where(participants, ranking, 2.).argmin(axis=0)
        self.threat = np.where(participants.any(axis=0), self.slot[self.rows, recent], -1)

    def facts(self, env):
        raw = env.observed()[self.focus].copy()
        legal = env.legal()[self.focus]
        board = self.board
        inject(board, raw, legal, self.newest)
        for i, label in enumerate(NUMBERS):
            board['players-unit-type-count', label] = self.seen[:, :, i]
            held = (env.job[self.focus] == i+1).sum(axis=1)
            board['unit-type-count-total', label] = board['unit-type-count', label]+held
        board['military-population',] = raw[:, 3:7].sum(1)+raw[:, 14:17].sum(1)
        age = (env.turn % PERIOD)*STEP*1000
        board['threat',] = np.column_stack((np.where(self.threat > 0, age, -1), self.threat,
                                             np.full((self.n, 2), -1)))
        return raw, legal

    def production(self, game, history, expected_mode, last_opponent_move):
        now = game.turn*STEP
        if len(history) != now-self.last_scan:
            raise ValueError('missing or future scan')
        vm, board = self.vm, self.board
        for second, real in enumerate(history, self.last_scan+1):
            # No scouting, threat or production data from the next pulse is used between decisions.
            if second == now:
                raw, legal = self.facts(game)
            board['game-time',] = START+second
            board['town-under-attack',] = real
            vm.scan(board)
            if second != now and (vm.goals[PULSE].any() or
                                  any(k[0] in ('train', 'research') for k in vm.orders)):
                raise ValueError('off-cycle production')
            self.scans += self.n
        self.last_scan = now
        actual = production(vm, self.n)
        np.testing.assert_equal(vm.goals[PULSE], 1)
        np.testing.assert_equal(vm.goals[ALARM], history[-1])
        np.testing.assert_equal(vm.goals[MODE], 2*expected_mode)
        if self.memory:
            np.testing.assert_equal(vm.goals[RECALLED], expected_mode & ~history[-1])
        target = vm.goals[TARGET]
        if (not board['player-in-game',][self.rows, target].all()
                or not (board['stance-toward',][self.rows, target] == 1).all()):
            raise ValueError('target outside room')
        counts = self.seen[self.rows, target]
        raw[:, 7:11], raw[:, 17:20] = counts[:, :4], counts[:, 4:]
        x = np.column_stack((np.ones(self.n, bool), raw[:, INDEX] >= THRESHOLDS))
        expected = np.where(expected_mode, command(x, legal, POLICY), command(x, legal, OLD))
        np.testing.assert_equal(expected, actual)
        np.testing.assert_equal(legal[self.rows, actual], True)
        self.sampled += self.n
        self.alerts += int(history[-1].sum())
        self.recalled += int((expected_mode & ~history[-1]).sum())
        self.different_target += int(((self.newest > 0) & (self.newest != target)).sum())
        self.different_order += int((last_opponent_move != actual).sum())
        for cmd, hits in vm.orders.items():
            if cmd[0] == 'train':
                self.trained += int(hits.sum())
            elif cmd[0] == 'research':
                self.research += int(hits.sum())
        self.sent += int((actual != IDLE).sum())
        self.commands.append(actual.copy())
        return actual

    def summary(self):
        if (self.scans != (1+(STEPS-1)*STEP)*self.n or self.sampled != STEPS*self.n
                or self.trained+self.research != self.sent):
            raise ValueError('incomplete script exercise')
        return dict(scans=self.scans, decisions=self.sampled, alerts=self.alerts,
                    recalled=self.recalled, after_contact=self.n*(STEPS-PERIOD),
                    other_target=self.different_target, other_move=self.different_order,
                    train=self.trained, research=self.research, wait=self.sampled-self.sent)
