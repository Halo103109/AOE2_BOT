"""Standalone 12-input early order scorer using an isolated, reversible goal mapping."""
from tools import net_decode, net_emit
from tools.net_fire_xs import _relocate

INPUTS = tuple(range(12400, 12412))
SCORES = tuple(range(12412, 12416))
ACK = 12416
HEADER, NATIVE = 'void abEarly() {', 'void abNet() {'
READ = {str(net_emit.RECEIPT_GOAL): str(ACK),
        **{str(net_emit.INPUT_BASE+i): str(g) for i, g in enumerate(INPUTS)}}
WRITE = {str(net_emit.RECEIPT_GOAL): str(ACK),
         **{str(net_emit.OUTPUT_BASE+i): str(g) for i, g in enumerate(SCORES)}}


def render(model):
    if net_emit.validate(model)[0] != len(INPUTS):
        raise ValueError('early order model needs 12 inputs')
    return _relocate(net_emit.render(model), NATIVE, HEADER, READ, WRITE)


def decode(source):
    text = _relocate(source, HEADER, NATIVE,
                     {v: k for k, v in READ.items()}, {v: k for k, v in WRITE.items()})
    model = net_decode.decode(text)
    if len(model['w1'][0]) != len(INPUTS):
        raise ValueError('early order model needs 12 inputs')
    return model
