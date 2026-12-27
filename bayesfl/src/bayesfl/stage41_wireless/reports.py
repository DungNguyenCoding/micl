"""Versioned control wire codecs. Layout and menu identities are SHA-256.

Report <4sQIBB32s32sH> + non-dense float64 tails.
Grant <4sQIId32s32s>: snapshot/client/count/bandwidth/menu/layout.
CSI is pre-shared in the fixed-channel experiment (zero per-round CSI bytes).
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import struct
import numpy as np
from ..stage41_sparse.protocol import keep_count
from .scores import METRICS

RATIOS = ('0.01','0.025','0.05','0.075','0.10','0.15','0.20',
          '0.25','0.35','0.50','0.65','0.75','0.90','1.0')
REPORT = struct.Struct('<4sQIBB32s32sH')
GRANT = struct.Struct('<4sQIId32s32s')


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def upload_bytes(d, bn_floats, m):
    if any(not isinstance(v, int) for v in (d, bn_floats, m)) or d < 1 or bn_floats < 0 or not 1 <= m <= d:
        raise ValueError('Invalid packet dimensions')
    return 12 + 4*bn_floats + 8*m + (0 if m == d else (d+7)//8)


@dataclass(frozen=True)
class Menu:
    d: int
    bn_floats: int
    counts: tuple[int, ...]

    def __post_init__(self):
        if not self.counts or tuple(sorted(set(self.counts))) != self.counts or self.counts[-1] != self.d:
            raise ValueError('Menu must be increasing, unique and include dense')
        for m in self.counts:
            upload_bytes(self.d, self.bn_floats, m)

    @classmethod
    def build(cls, d, bn_floats, ratios=RATIOS):
        counts = sorted({1, d} | {keep_count(d, r) for r in ratios})
        dense = upload_bytes(d, bn_floats, d)
        # Dense dominates an option with no smaller payload. For tiny D,
        # dense can itself be the cheapest option; do not force a bitmap.
        return cls(d, bn_floats, tuple(m for m in counts if m == d or upload_bytes(d, bn_floats, m) < dense))

    @property
    def identity(self):
        return digest(self.to_dict())

    @property
    def costs(self):
        return np.array([8*upload_bytes(self.d, self.bn_floats, m) for m in self.counts], dtype=np.float64)

    def to_dict(self):
        return dict(schema='pvi_menu_v1', d=self.d, bn_floats=self.bn_floats, counts=list(self.counts))


def _hash(s):
    if not isinstance(s, str) or len(s) != 64:
        raise ValueError('Expected SHA-256 identity')
    try:
        return bytes.fromhex(s)
    except ValueError as exc:
        raise ValueError('Expected SHA-256 hex') from exc


def _identity(version, client):
    if type(version) is not int or type(client) is not int or not 0 <= version < 2**64 or not 0 <= client < 2**32:
        raise ValueError('Invalid version/client ID')


def report_bytes(menu):
    return REPORT.size + 8*(len(menu.counts)-1)


def encode_report(version, client, selector, metric, menu, layout_id, tails):
    _identity(version, client)
    if selector not in METRICS or metric not in METRICS:
        raise ValueError('Invalid report metric')
    tails = np.asarray(tails, dtype=np.float64)
    if (tails.shape != (len(menu.counts),) or not np.isfinite(tails).all() or
            (tails < 0).any() or tails[-1] != 0 or (np.diff(tails) > 0).any()):
        raise ValueError('Invalid/nonmonotone menu tails')
    return REPORT.pack(b'PWR1',version,client,METRICS.index(selector),METRICS.index(metric),
                       _hash(menu.identity),_hash(layout_id),len(tails)-1) + tails[:-1].astype('<f8').tobytes()


def decode_report(wire, version, client, selector, metric, menu, layout_id):
    if not isinstance(wire, bytes) or len(wire) != report_bytes(menu):
        raise ValueError('Invalid report length')
    expected = (b'PWR1',version,client,METRICS.index(selector),METRICS.index(metric),
                _hash(menu.identity),_hash(layout_id),len(menu.counts)-1)
    if REPORT.unpack(wire[:REPORT.size]) != expected:
        raise ValueError('Report identity mismatch')
    tails = np.r_[np.frombuffer(wire, dtype='<f8', offset=REPORT.size), 0.].copy()
    if not np.isfinite(tails).all() or (tails < 0).any() or (np.diff(tails) > 0).any():
        raise ValueError('Invalid report tails')
    return tails


@dataclass(frozen=True)
class Grant:
    version: int
    client: int
    count: int
    bandwidth_hz: float
    menu_id: str
    layout_id: str

    def encode(self):
        _identity(self.version, self.client)
        if type(self.count) is not int or not 1 <= self.count < 2**32 or not math.isfinite(self.bandwidth_hz) or self.bandwidth_hz <= 0:
            raise ValueError('Invalid grant')
        return GRANT.pack(b'PWG1',self.version,self.client,self.count,self.bandwidth_hz,_hash(self.menu_id),_hash(self.layout_id))

    @classmethod
    def decode(cls, wire, version, client, menu, layout_id):
        if not isinstance(wire, bytes) or len(wire) != GRANT.size:
            raise ValueError('Invalid grant length')
        magic,v,c,m,b,mid,lid = GRANT.unpack(wire)
        if (magic != b'PWG1' or v != version or c != client or mid != _hash(menu.identity) or
                lid != _hash(layout_id) or m not in menu.counts or not math.isfinite(b) or b <= 0):
            raise ValueError('Grant identity/count/bandwidth mismatch')
        return cls(v,c,m,b,mid.hex(),lid.hex())
