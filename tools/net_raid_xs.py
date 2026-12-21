"""Standalone 12-input pursuit scorer using an isolated, reversible goal mapping."""
from tools import net_decode, net_emit
from tools.net_fire_xs import _relocate

INPUTS = tuple(range(12300, 12312))
SCORES = tuple(range(12312, 12316))
ACK = 12316
HEADER, NATIVE = 'void abRaid() {', 'void abNet() {'
READ = {str(net_emit.RECEIPT_GOAL): str(ACK),
        **{str(net_emit.INPUT_BASE+i): str(g) for i, g in enumerate(INPUTS)}}
WRITE = {str(net_emit.RECEIPT_GOAL): str(ACK),
         **{str(net_emit.OUTPUT_BASE+i): str(g) for i, g in enumerate(SCORES)}}


def render(model):
    if net_emit.validate(model)[0] != len(INPUTS):
        raise ValueError('pursuit model needs 12 inputs')
    return _relocate(net_emit.render(model), NATIVE, HEADER, READ, WRITE)


def decode(source):
    text = _relocate(source, HEADER, NATIVE,
                     {v: k for k, v in READ.items()}, {v: k for k, v in WRITE.items()})
    model = net_decode.decode(text)
    if len(model['w1'][0]) != len(INPUTS):
        raise ValueError('pursuit model needs 12 inputs')
    return model
