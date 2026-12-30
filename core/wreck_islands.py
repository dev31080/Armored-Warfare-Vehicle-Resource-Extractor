"""Static, verified cuts for disconnected detail islands on damaged bodies.

Each interval below is a union of complete connected pieces, identified by the
two input assets and the order of the triangle index stream. No distance rule is
applied to an unknown vehicle, source revision or converter layout.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


# tag, intact detail, damaged support in the same folder, node, face count,
# fingerprint, half-open face intervals. See the three-mode source review.
_RULES = (
    ('AFT-10_Hull01', 'td/aft-10/aft-10_smokecaps.cgf',
     'aft-10--aft-10_damaged.cga', 'smoke_caps', 576,
     '4a45f982a05acbc123cf167d2e7bbd05', ((48, 96), (480, 528))),
    ('Ajax_Hull01', 'afv/ajax/ajax_smokecaps_turret.cgf',
     'ajax_turret_damaged.cgf', 'smoke_caps', 2112,
     'fb96affa1ae9357d4796c9dd36e09bea', ((0, 1296), (1620, 2016), (2088, 2112))),
    ('Altay_Hull01', 'mbt/altay/altay_smokecaps_turret.cgf',
     'altay_turret_altay_damaged.cgf', 'smoke_caps', 4416,
     '1e2a3096f77557614ab641595eaef5f0', ((92, 184), (460, 552), (644, 828), (1104, 1196), (1288, 1380), (1472, 1840), (2392, 2576), (3312, 3680), (4232, 4416))),
    ('CATTB_Hull01', 'mbt/cattb/cattb_smokecaps_turret_cattb.cgf',
     'cattb_th4_turret_damaged.cgf', 'smoke_caps', 4896,
     '93a3d2f359f8be3ee2fe580e0187c718', ((0, 4896),)),
    ('CATTB_Hull01', 'mbt/cattb/cattb_smokecaps_turret_cattb.cgf',
     'cattb_turret_cattb_damaged.cgf', 'smoke_caps', 4896,
     '06a59dc537d18709bc953e5990c64ad0', ((0, 272), (816, 1360), (1904, 2176), (2448, 2992), (3808, 4352), (4624, 4896))),
    ('EBRC-Jaguar_Hull01', 'afv/ebrc-jaguar/jaguar_smokecaps_turret.cgf',
     'jaguar_turret_damaged.cgf', 'smoke_caps', 2768,
     'ea93cfc75576ec137d2d3e1c91e41098', ((0, 346), (2076, 2422))),
    ('LynxSkyranger_Hull01', 'afv/lynxskyranger/lynxskyranger_smokecaps_turret.cgf',
     'lynxskyranger_turret_damaged.cgf', 'smoke_caps', 1008,
     '1732924132d8aaabd45a80e6f861a02a', ((0, 56), (448, 616), (952, 1008))),
    ('M48-GAU-8_Hull01', 'afv/m48-gau8/m48-gau8_smokecaps_turret_gau8.cgf',
     'm48-gau8_turret_gau8_damaged.cgf', 'smoke_caps', 408,
     '2865fdd507883874618a2cd5fb515aa9', ((204, 408),)),
    ('Pantsir-S1_Hull01', 'td/pantsir-s1/pantsir-s1_smokecaps_hull.cgf',
     'pantsir-s1--hull_damaged.cga', 'smoke_caps', 496,
     '871d66a393fb3193d776da935902cdf0', ((0, 32), (64, 96), (128, 142), (156, 188), (220, 234))),
    ('Taifun-VDV_Hull01', 'afv/taifun-vdv/taifun-vdv_smokecaps_turret.cgf',
     'taifun-vdv_turret_damaged.cgf', 'smoke_caps', 936,
     'd6c37ea5796430f918057552fb0926b6', ((0, 624),)),
    ('Stridsvagn2000_Hull01', 'mbt/strv2000/strv2000_smokecaps_turret_strv2000.cgf',
     'strv2000_turret_strv2000_damaged.cgf', 'smoke_caps', 1392,
     'c76d3badaa0b269828d63d8e6bdb9d94', ((0, 232), (812, 928), (1160, 1276))),
    ('TOS-1M_Hull01', 'td/tos-1m/tos-1m_smokecaps_hull.cgf',
     'tos-1m--tos-1m_damaged.cga', 'smoke_caps', 184,
     '301500d6886bfee9711e3e345d33165d', ((100, 156),)),
    ('Type99A2_Hull01', 'mbt/type99a/type99a_smokecaps_turret.cgf',
     'type99a_turret_damaged.cgf', 'smoke_caps', 780,
     '9cf8a247ef647e310fb88851cfbee4d6', ((156, 234), (312, 546))),
    ('Type99A2-140_Hull01', 'mbt/type99a/type99a_smokecaps_turret.cgf',
     'type99a_turret_damaged.cgf', 'smoke_caps', 780,
     '9cf8a247ef647e310fb88851cfbee4d6', ((156, 234), (312, 546))),
    ('Type99A2-BTN_Hull01', 'mbt/type99a/type99a_smokecaps_turret.cgf',
     'type99a_turret_damaged.cgf', 'smoke_caps', 780,
     '9cf8a247ef647e310fb88851cfbee4d6', ((156, 234), (312, 546))),
    ('Msta-S_Hull01', 'spg/msta-s/msta-s_smokecaps_turret_msta-s.cgf',
     'msta-s_turret_msta-s_damaged.cgf', 'smoke_caps', 216,
     'd9241073f04af301b5009c1b383ac636', ((36, 108),)),
    ('Object292_Hull01', 'mbt/object292/object292_turret_smoke_launchers.cgf',
     'object292_turret_damaged.cgf', 'smoke_caps', 1776,
     '9d1af89d4ce741dfacd79e9d4c3bc787', ((0, 1776),)),
    ('Bulsae-6_Hull01', 'td/bulsae-6/bulsae-6_smokecaps.cgf',
     'bulsae-6_turret_damaged.cgf', 'smoke_caps', 1512,
     '80ee97777865f0af2a0accf6ed8191b5', ((0, 504), (756, 1008))),
    ('AS-90_Hull01', 'spg/as-90/as-90_smokecaps_turret.cgf',
     'as-90_turret_damaged.cgf', 'smoke_caps', 680,
     'dfb3a6fbc7ccdc8c825baab0e59cabd7', ((68, 136), (272, 408), (476, 612))),
    ('ASCOD-LT-105_Hull01', 'lt/ascodlt-105/ascodlt-105_smokecaps_turret.cgf',
     'ascodlt-105_turret_damaged.cgf', 'smoke_caps', 1092,
     '6884c0c15f3477d549cff6ddfadf7970', ((234, 390), (780, 936))),
    ('ASCOD-LT-105_Hull01', 'lt/ascodlt-105/ascodlt-105_smokecaps_turret02.cgf',
     'ascodlt-105_cannonbase02_damaged.cgf', 'smoke_caps', 624,
     '95816132f80c972445bc34ac42fe0f66', ((78, 390), (546, 624))),
    ('BM-Oplot_Hull01', 'mbt/oplot/bm-oplot_smokecaps_turret.cgf',
     'bm-oplot_turret_bm-oplot_damaged.cgf', 'smoke_caps', 1296,
     '117c1c4871c1e130dc261adffeb2f4b6', ((540, 648),)),
    ('BMP-Kurganets-25_Hull01', 'afv/kurganec-25/kurganec25_smokecaps_hull.cgf',
     'kurganec25--kurganec25epochabp6_damaged.cga', 'hull', 4080,
     '9923d602d59d40c9728e5bc43540fc03', ((1008, 1296), (1440, 1728), (1872, 2016), (3300, 3420), (3480, 3600), (3660, 3720))),
    ('KF51-Panther_Hull01', 'mbt/kf51-panther/kf51-panther_smokecaps_turret.cgf',
     'kf51-panther_turret_damaged.cgf', 'smoke_caps', 928,
     '5cdb67f92fe371b6704122c6d46f25a8', ((754, 812),)),
    ('Namer-IFV_Hull01', 'afv/namer/namer_smokecaps_hull.cgf',
     'namer--namer_damaged.cga', 'hull', 1404,
     'a16760ee07225ba2f20bf4e35e0f10fa', ((1080, 1188),)),
    ('Type99A_Hull01', 'mbt/type99a/type99a_smokecaps_turret.cgf',
     'type99a_turret_damaged.cgf', 'smoke_caps', 780,
     '9cf8a247ef647e310fb88851cfbee4d6', ((156, 234), (312, 546))),
    ('ZTQ-15_Hull01', 'lt/ztq-15/ztq-15_smokecaps_turret_ztq-15.cgf',
     'ztq-15_turret_ztq-15_damaged.cgf', 'smoke_caps', 1728,
     '82b23aafc27969901723d6bef4d0e694', ((0, 108), (360, 396), (720, 972), (1224, 1260))),
)
WRECK_ISLAND_VEHICLES = frozenset(r[0] for r in _RULES)


def _fingerprint(source: Path, support: Path, indices: np.ndarray) -> str:
    h = hashlib.sha256()
    for path in (source, support):
        h.update(hashlib.sha256(path.read_bytes()).digest())
    h.update(np.asarray(indices, dtype="<u4").tobytes())
    return h.hexdigest()[:32]


def disconnected_masks(tag: str, rows: list[dict], cuts: dict, source_dir: Path) -> None:
    """Union a verified mask with prior overlap cuts. Leave unmatched data alone."""
    if tag not in WRECK_ISLAND_VEHICLES:
        return
    visible = {row["part"].source_path for row in rows}
    for vehicle, asset, parent, node, count, token, spans in _RULES:
        if vehicle != tag:
            continue
        source = "objects/vehicles/" + asset
        support = source.rsplit("/", 1)[0] + "/" + parent
        if support not in visible:
            continue
        if vehicle == "BMP-Kurganets-25_Hull01":
            turret = source.rsplit("/", 1)[0] + "/kurganec25_turret02_damaged.cgf"
            if turret not in visible:
                continue
            try:
                token2 = hashlib.sha256((source_dir / turret).read_bytes()).hexdigest()[:32]
            except OSError:
                continue
            if token2 != "1c1b7bf334464b307929d431670ac5c0":
                continue
        if vehicle == "Object292_Hull01":
            # The intact groups sit across six different receiver panels.
            # Require every tested damaged partner, not just the main shell.
            directory = source.rsplit("/", 1)[0]
            panels = tuple(f"{directory}/object292_era{k:02d}_turret_damaged.cgf"
                           for k in (1, 2, 3, 8, 9, 10))
            if not visible.issuperset(panels):
                continue
            try:
                group = b"".join(hashlib.sha256((source_dir / p).read_bytes()).digest()
                                 for p in panels)
            except OSError:
                continue
            if hashlib.sha256(group).hexdigest()[:32] != "3579e31f42c10e77f27b033d243e0fb5":
                continue
        candidates = [row for row in rows if row["part"].source_path == source
                      and len(row["indices"]) == count]
        if len(candidates) != 1:
            continue
        row = candidates[0]
        part = row["part"]
        if part.explicit_placement or part.attach_transform is not None or part.parent_node != node:
            continue
        try:
            actual = _fingerprint(source_dir / source, source_dir / support, row["indices"])
        except OSError:
            continue
        if actual != token:
            continue
        mask = np.zeros(count, dtype=bool)
        for start, stop in spans:
            mask[start:stop] = True
        pair = row["mesh"], row["prim"]
        if vehicle == "ZTQ-15_Hull01":
            # Apply only to the exact remainder of the damaged body's embedded faces.
            existing = cuts.get(Path(part.glb_path), {}).get(pair)
            if existing is None or not np.array_equal(existing, ~mask):
                continue
        by_mesh = cuts.setdefault(Path(part.glb_path), {})
        by_mesh[pair] = mask | by_mesh.get(pair, False)
