"""Verify locally available game opponents separately from simulation policies."""
from hashlib import sha256
import json
from pathlib import Path

from tools import (net_ablation, net_match_hosts, native_core, native_opponents,
                   xs_archive)


def hosts(game_root, releases, *, build):
    """A hash identifies a package. It does not prove it was selected at runtime."""
    if game_root is None or type(build) is not int:
        raise ValueError('specify game root and observed build')
    releases = Path(releases)
    verified = native_opponents.official_identity(game_root, build)
    if verified['status'] != 'verified':
        raise ValueError('official AI tree or build changed')
    entries = [dict(id='official-extreme', kind='official', verified=True,
                    sha256=verified['tree_sha256'], version=str(build))]
    for prior in (native_core.stock_recipe(), native_core.recipe()):
        blob = (releases/(prior['mod']+'.zip')).read_bytes()
        native_core.check(blob, prior)
        entries.append(dict(id=prior['name'], kind='builder' if prior['name'] == 'AB-Stock' else 'bot',
                            version=prior['version'], verified=True, sha256=prior['zip_sha256']))

    def add(record, version):
        blob = (releases/(record['mod']+'.zip')).read_bytes()
        if sha256(blob).hexdigest() != record['zip_sha256']:
            raise ValueError('unmatched release archive')
        name = record['name']
        files = xs_archive.read_zip(blob, name)
        if sha256(files[name+'.per']).hexdigest() != record['per_sha256']:
            raise ValueError('unmatched script')
        entries.append(dict(id=name, kind='bot', version=version, verified=True,
                            sha256=record['zip_sha256']))

    for path in (net_ablation.link.EARLY_LOCK, net_ablation.link.ARC_LOCK):
        receipt = json.loads(path.read_bytes())
        add(receipt, receipt['version'])
    study = json.loads(net_ablation.LOCK.read_bytes())
    for r in study['arms'].values():
        add(r, study['version'])
    return dict(schema='ab.game.hosts.v1', host='game',
                entries=net_match_hosts.validate(entries, host='game'),
                unavailable={'immortal': 'standalone original requires separate provenance and pin'},
                loaded=False, difficulty='Extreme')
