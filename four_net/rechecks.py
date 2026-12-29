"""Per-invocation standard game limits and independently pinned replay receipts."""
from __future__ import annotations

from pi_match.contract import ordered_profile
from training.loop.protocol import digest, fingerprint, require, unseal
from training.open_parallel import guard

VERSION = 'ab.standard-land.full-replay.v1'


class GameBudget:
    """One allowance across train and dev. Nothing in the game directory grants replay credit."""

    def __init__(self, max_new_games, max_replay_games, *, manifest=None, report=None, pin=None):
        self.limits = dict(new=0 if max_new_games is None else max_new_games, replay=max_replay_games)
        require(all(type(n) is int and n >= 0 for n in self.limits.values()), 'invalid game budget')
        self.used = dict(new=0, replay=0)
        self.required = self.reused = 0
        self.manifest = manifest
        self.proofs = {}
        self.imported = {}
        self.expected = {}
        self.stages = {}
        self.recoveries = {}
        if report is not None or pin is not None:
            require(fingerprint(pin) and fingerprint(manifest), 'independent replay report and pin required')
            prior = unseal(report, pin)
            require(prior['manifest_sha256'] == manifest and prior['promotion'] is False
                    and prior['replay_version'] == VERSION and isinstance(prior['replay_proofs'], dict)
                    and prior['replay_proofs'], 'wrong or empty replay report')
            spent = prior['game_budget']['replay']
            require(0 <= spent['used'] <= spent['limit'] and spent['remaining'] == spent['limit']-spent['used']
                    and 0 <= spent['reused'] <= len(prior['replay_proofs']) <= spent['used']+spent['reused'],
                    'unaccounted replay proof')
            self.imported = prior['replay_proofs']

    def binding(self, slate):
        # The manifest pins the exact BOT and SIM, script approvals, weights and
        # settings. The actual schedule adds the dev candidate and both controllers.
        require(slate.manifest == self.manifest, 'foreign game inventory manifest')
        settings = slate.schedule['settings']
        return dict(version=VERSION, manifest=slate.manifest, schedule=digest(slate.schedule),
                    profile=ordered_profile(settings['rules'], settings['book']))

    @staticmethod
    def proof(binding, row):
        return dict(binding, summary=digest(row), evidence=row['evidence'], recording=row['recording'])

    def preflight(self, *slates):
        require(not self.stages, 'duplicate game preflight')
        for slate in slates:
            binding = self.binding(slate)
            # Even an empty dev prefix has a frozen candidate, settings and schedule.
            self.stages[digest(binding)] = set(slate.cached), digest(slate.recoveries)
            self.recoveries.update(slate.recoveries)
            for key, row in slate.cached.items():
                self.expected[key] = self.proof(binding, row)
        require(all(r['manifest'] == self.manifest for r in self.recoveries.values()),
                'foreign interrupted game manifest')
        require(all(k in self.expected and self.expected[k] == v for k, v in self.imported.items()),
                'foreign or stale replay proof')
        self.proofs = dict(self.imported)
        self.reused = len(self.imported)
        # A proof is only eligible for a committed summary. Reserve a new
        # start if publication stopped before even the tape was saved.
        new = sum(s.new_starts for s in slates)
        self.required = len(self.expected)-len(self.proofs)+len(self.recoveries)-new
        self.check_replays(self.required)
        if new > self.remaining('new'):
            raise guard.Paused('new-game-budget-reached')

    def stage(self, slate):
        if not self.stages:
            self.preflight(slate)
        binding = self.binding(slate)
        require(self.stages.get(digest(binding)) == (slate.cached.keys(), digest(slate.recoveries))
                and all(self.expected[k] == self.proof(binding, row) for k, row in slate.cached.items()),
                'changed games after replay preflight')
        hits = slate.cached.keys() & self.proofs.keys()
        self.check_replays(len(slate.cached)-len(hits)+len(slate.recoveries)-slate.new_starts)
        if slate.new_starts > self.remaining('new'):
            raise guard.Paused('new-game-budget-reached')
        return hits

    def verified(self, key, summary):
        # Called only after dispatch has matched a successful independent child
        # acknowledgement to the process, coordinator and original game.
        require(key not in self.proofs and self.expected[key]['summary'] == summary
                and len(self.proofs) < self.used['replay']+self.reused,
                'unexpected replay acknowledgement')
        if self.manifest is not None:
            self.proofs[key] = self.expected[key]

    def remaining(self, kind):
        return self.limits[kind]-self.used[kind]

    def check_replays(self, count):
        if count > self.remaining('replay'):
            raise guard.Paused('replay-game-budget-reached')

    def check_start(self, cached):
        if cached:
            self.check_replays(1)
        elif not self.remaining('new'):
            raise guard.Paused('new-game-budget-reached')

    def started(self, cached):
        self.used['replay' if cached else 'new'] += 1

    def report(self):
        games = {k: dict(limit=v, used=self.used[k], remaining=self.remaining(k)) for k, v in self.limits.items()}
        games['replay'].update(required=self.required, reused=self.reused)
        return dict(game_budget=games, replay_version=VERSION, replay_proofs=self.proofs,
                    interrupted_at_start=self.recoveries)
