"""Pinned author compiler binaries for local Strategy Builder compilation. Never executed here.

By default only root/bin/... is read and verified. Only binaries(root, restore=True) touches the
network, and only for a missing file, from the pinned raw.githubusercontent.com commit URL.
"""
from hashlib import sha1, sha256
import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from tools.teacher_audit import MANIFEST, UPSTREAM, check_digest, local, validate

COMMIT = 'da13a7413e017d31bdb681a2df7f3f78f1c1c450'
HOST = 'raw.githubusercontent.com'
FILES = {
    'bin/AICompilerDE.exe': ('64f7925f49b08d6305b60223f8d2adb5bb72f89fd0e2e3f9c271f5ee7f317986', 3291136),
    'bin/xlnt.dll': ('68823c3b10cf021f9561ce26d6777030bba78a3eceb719ea237ea73af2cb6d6e', 1660928),
}
TIMEOUT = 30


def blob_id(data):
    return sha1(b'blob %d\0' % len(data) + data).hexdigest()


def pins(manifest=None):
    """(sha256, length, git blob id) per file, cross-checked against the teacher manifest."""
    if manifest is None:
        manifest = json.loads(Path(MANIFEST).read_text(encoding='utf8'))
    validate(manifest)
    if manifest['builder']['alpha']['commit'] != COMMIT:
        raise ValueError('alpha commit differs from pinned compiler commit')
    blobs = manifest['upstream_blobs_only']
    return {name: (check_digest(digest), size, check_digest(blobs[name], 40))
            for name, (digest, size) in FILES.items()}


def verify(data, name, pin):
    digest, size, blob = pin
    if len(data) != size or data[:2] != b'MZ' or sha256(data).hexdigest() != digest or blob_id(data) != blob:
        raise ValueError(f'changed content: {name}')
    return data


class _SameHost(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl)[:2] != ('https', HOST):
            raise ValueError('external redirect refused')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


opener = build_opener(_SameHost)


def fetch(name, size):
    url = f'{UPSTREAM}/{COMMIT}/{name}'
    if urlsplit(url)[:2] != ('https', HOST):
        raise ValueError('unexpected upstream')
    with opener.open(url, timeout=TIMEOUT) as response:
        if urlsplit(response.geturl())[:2] != ('https', HOST):
            raise ValueError('external redirect refused')
        return response.read(size + 1)


def binaries(root: Path, *, restore=False) -> dict[str, bytes]:
    """Verified bytes of the pinned binaries. Missing files are fetched only when restore=True."""
    root, result = Path(root), {}
    for name, pin in pins().items():
        dest = local(root, name)  # rejects paths and symlinks resolving outside root
        if restore and not dest.exists() and not dest.is_symlink():
            data = verify(fetch(name, pin[1]), name, pin)
            dest.parent.mkdir(parents=True, exist_ok=True)
            local(root, name)  # re-check after creating parents
            with dest.open('xb') as out:
                out.write(data)
        with dest.open('rb') as f:
            result[name] = verify(f.read(pin[1] + 1), name, pin)
    return result
