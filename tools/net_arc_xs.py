"""Portable scoring site for the 0.7.1 observation study."""
from tools import net_decode, net_emit
from tools.net_fire_xs import _relocate

INPUTS = tuple(range(12500, 12512))
SCORES = tuple(range(12512, 12516))
ACK = 12516
HEADER, NATIVE = 'void abArc() {', 'void abNet() {'
READ = {str(net_emit.RECEIPT_GOAL): str(ACK),
        **{str(net_emit.INPUT_BASE+i): str(g) for i, g in enumerate(INPUTS)}}
WRITE = {str(net_emit.RECEIPT_GOAL): str(ACK),
         **{str(net_emit.OUTPUT_BASE+i): str(g) for i, g in enumerate(SCORES)}}


def render(model):
    if net_emit.validate(model)[0] != len(INPUTS):
        raise ValueError('arc model needs 12 inputs')
    return _relocate(net_emit.render(model), NATIVE, HEADER, READ, WRITE)


def decode(source):
    text = _relocate(source, HEADER, NATIVE,
                     {v: k for k, v in READ.items()}, {v: k for k, v in WRITE.items()})
    model = net_decode.decode(text)
    if len(model['w1'][0]) != len(INPUTS):
        raise ValueError('arc model needs 12 inputs')
    return model
