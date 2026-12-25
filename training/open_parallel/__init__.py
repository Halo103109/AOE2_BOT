"""Several games of one frozen study at once, with the study folder of the one-process collector.

One coordinator is the only writer of a study. Every worker is a process of its own, plays exactly one
scheduled game (with all its Q forks) or proves exactly one recorded game, and writes only into its own
staging folder. The coordinator checks what came back with the producer's own readers and publishes it
strictly in the frozen order, and only while the producer's own stop rule still asks for that game.

Nothing here belongs to a recorded identity. All playing, naming, judging and proving is done by the
code of the producer checkout, see source.py. The modules are loaded by path under the name
open_parallel, so that they never mix with the packages of an older producer.
"""
