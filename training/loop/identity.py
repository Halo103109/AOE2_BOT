"""The name of one game, which must not depend on how its settings happen to be written down.

A recording keeps the exact text of its specification, because the engine treats the order of
depots and technologies in it as meaningful. The archive stores settings as canonical JSON, which
sorts keys. Up to runner v3 a match was named after the text, so a game set up again from its own
archive got another name although every value was equal.

From v4 the name covers the parsed settings. The text stays in the sealed snapshot and in the
session checksum, and a replay always starts from it. The version is part of the header, so no
name of one version can equal a name of the other. Older recordings keep the names they have.
"""
from __future__ import annotations

import json

from .protocol import digest

VERSION = 'ab.loop.runner.v4'
# Snapshot fields that describe what was played, not which game it is.
PLAYED = ('tape', 'session', 'memory', 'execution', 'branch')


def header(body):
    """The part of a snapshot body that its match is named after."""
    return {k: v for k, v in body.items() if k not in PLAYED}


def match(head):
    """The match id of a header, by the rule of the version it names."""
    if head.get('version') != VERSION:
        return digest(head)
    return digest(dict(head, specification=json.loads(head['specification'])))
