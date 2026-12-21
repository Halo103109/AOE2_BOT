"""Merge the five AB-Core XS network scripts into one file and split it back byte for byte.

Each source is the ASCII LF bytes of xs_study._artifact: the compact abPredict() network, then
abObservationReset() and abObserve(). Every source is matched as text by xs_expand.expand,
xs_readback.decode and xs_observe_vm.Program and is never executed. Only the three function
names get a topic prefix; Goal numbers stay shared because the host calls one topic at a time.
Weights and their SHA-256 are verified by the caller, not here.
"""
import re

from tools import xs_expand, xs_observe_vm, xs_readback

TOPICS = {"E03": "abE03", "E04": "abE04", "cavalry": "abCavalry", "siege": "abSiege", "naval": "abNaval"}
HEADER = "// ab-core.mux.v1 five XS networks, shared Goals, one topic called at a time\n"
MARK = "// ab-core.mux topic {}\n"
ADAPTER = "void abObservationReset() {"
NAMES = r"(Predict|ObservationReset|Observe)\("
FEATURE, LEGAL, OUT = xs_readback.FEATURE, xs_readback.LEGAL, xs_readback.OUT


def _ascii(blob, what):
    if type(blob) is not bytes:
        raise TypeError(f"{what}: expected bytes, got {type(blob).__name__}")
    if not blob.isascii() or b"\r" in blob or not blob.endswith(b"}\n"):
        raise ValueError(f"{what}: must be ASCII with LF line ends ending in one final LF")
    return blob.decode("ascii")


def _check(text, what):
    """Return text if it is exactly one network plus its own observation adapter."""
    body, marker, tail = text.partition(ADAPTER)
    if not marker or ADAPTER in tail:
        raise ValueError(f"{what}: need exactly one abObservationReset")
    try:
        params = xs_readback.decode(xs_expand.expand(body))
        program = xs_observe_vm.Program(marker + tail)
    except ValueError as err:
        raise ValueError(f"{what}: {err}") from None
    if len(re.findall(r"\bab" + NAMES, text)) != 4:  # three definitions and one abPredict() call
        raise ValueError(f"{what}: abObserve must call abPredict exactly once")
    ok = program.functions["abObserve"][-1][1]
    flat = [s[4] if s[0] == "if" else s for s in ok]
    features = {s[1] for s in flat if s[0] in ("set", "copy") and s[1] < LEGAL}
    legal = {s[1] for s in program.functions["abObservationReset"] if LEGAL <= s[1] < OUT}
    if (features != set(range(FEATURE, FEATURE + len(params["mean"])))
            or legal != set(range(LEGAL, LEGAL + len(params["b2"])))
            or sum(s == ("predict",) for s in ok) != 1):
        raise ValueError(f"{what}: observation adapter does not match the network")
    return text


def merge(sources: dict[str, bytes]) -> bytes:
    """Return the five sources, renamed per topic, in fixed topic order as ASCII LF bytes."""
    if type(sources) is not dict or set(sources) != set(TOPICS):
        raise ValueError(f"sources must have exactly the topics {sorted(TOPICS)}")
    texts = {t: _check(_ascii(sources[t], t), t) for t in TOPICS}
    if len(set(texts.values())) != len(TOPICS):
        raise ValueError("two topics carry byte-identical sources")
    out = [HEADER]
    for topic, prefix in TOPICS.items():
        out += [MARK.format(topic), re.sub(r"\bab" + NAMES, prefix + r"\1(", texts[topic])]
    return "".join(out).encode("ascii")


def split(blob: bytes) -> dict[str, bytes]:
    """Return the original source of every topic; reject anything merge() would not output."""
    text, topics = _ascii(blob, "blob"), list(TOPICS)
    if not text.startswith(HEADER):
        raise ValueError("missing ab-core.mux.v1 header")
    pos, out = len(HEADER), {}
    for i, topic in enumerate(topics):
        mark = MARK.format(topic)
        if not text.startswith(mark, pos):
            raise ValueError(f"expected {mark.strip()!r} at offset {pos}")
        start = pos + len(mark)
        pos = text.find(MARK.format(topics[i + 1]), start) if i + 1 < len(topics) else len(text)
        if pos < 0:
            raise ValueError(f"missing section after {topic}")
        section = re.sub(r"\b" + TOPICS[topic] + NAMES, r"ab\1(", text[start:pos])
        out[topic] = section.encode("ascii")
    if merge(out) != blob:
        raise ValueError("blob is not the standard merge of its sections")
    return out
