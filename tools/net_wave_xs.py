"""Independent goal range for the second-order model. No shared ACK or scores."""
from tools import net_decode, net_emit
from tools.net_fire_xs import _relocate

INPUTS = tuple(range(12700, 12712))
SCORES = tuple(range(12712, 12716))
ACK = 12716
HEADER, NATIVE = 'void abWave() {', 'void abNet() {'
READ = {str(net_emit.RECEIPT_GOAL): str(ACK),
        **{str(net_emit.INPUT_BASE+i): str(g) for i, g in enumerate(INPUTS)}}
WRITE = {str(net_emit.RECEIPT_GOAL): str(ACK),
         **{str(net_emit.OUTPUT_BASE+i): str(g) for i, g in enumerate(SCORES)}}


def render(model):
    if net_emit.validate(model) != (12, 32):
        raise ValueError('wave requires twelve inputs and thirty-two hidden units')
    return _relocate(net_emit.render(model), NATIVE, HEADER, READ, WRITE)


def decode(source):
    model = net_decode.decode(_relocate(source, HEADER, NATIVE,
                              {v: k for k, v in READ.items()}, {v: k for k, v in WRITE.items()}))
    if net_emit.validate(model) != (12, 32):
        raise ValueError('invalid wave model')
    return model
