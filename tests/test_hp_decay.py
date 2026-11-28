"""HP依存ダメージの「倍率 → 減衰」の順 (docs/mixed.md §7) の検証。

ゲームでは HP 倍率を掛けた後の 1 Hit に減衰が掛かる: 実ダメージ = g(倍率(H)·x)。
倍率·x が減衰の屈曲点 (4,000,000) を超えうる HP依存ヒットは積の構造を壊すので、
mixed.py は d ブロック (状態ごとの一様箱分解) で解く。正解基準は漸化式を直接回す
Monte Carlo (mc_mixed) と、高解像度 DP との自己収束。JS 移植 (assets/cos.js) も
Python と突き合わせる (Node が無ければ skip)。

あわせて、従来から混在モデルにあった「状態 0 の点質量 (先頭ヒットの miss) が
アフィンカーネルの補間で化ける」不具合の回帰試験も置く。
"""
import json
import math
import shutil
import subprocess

import numpy as np
import pytest

from app.backend import restart_mixed, restart_save
from app.backend.cos import DECAY_KNEE, HPParams, ProductDist, decay_ext
from app.backend.mixed import (
    MixedDist,
    blocks_from_specs,
    build_dist_auto,
    build_mixed_dist,
    has_decay,
    hit_kinds,
    hit_specs_from_cards,
    increment_boxes,
    mc_mixed,
    mixed_support,
    normalize_specs,
)
from app.backend.simulation import DAMAGE_FUNC, decay

HP_DICT = dict(H=100e6, H1=100e6, R0=1.0, R1=2.0)


def _hp():
    return HPParams(**HP_DICT)


def _mika(k=1.0, evade=10, hits=1):
    """HP0 時 (倍率 R0=1) の基礎ダメージ。満 HP では倍率 2 で 10M〜12M に届く。"""
    return dict(crit_min=5.0e6 * k, crit_max=6.0e6 * k, normal_min=2.5e6 * k,
                normal_max=3.0e6 * k, hits=hits, crit_rate=60, evade_rate=evade,
                hp_dep=[1])


def _other():
    return dict(crit_min=2.0e6, crit_max=2.4e6, normal_min=1.0e6, normal_max=1.2e6,
                hits=2, crit_rate=60, evade_rate=0, hp_dep=[])


def _specs(cards):
    return hit_specs_from_cards(cards, 0, 0, "pre_decay")


def _mc(specs, hp, n=1_000_000, seed=7):
    return mc_mixed(specs, hp, n, np.random.default_rng(seed))


# ---------------------------------------------------------------------------
# 減衰関数・ヒット種別
# ---------------------------------------------------------------------------
def test_decay_ext_matches_table_and_is_identity_below_zero():
    xs = np.concatenate([np.linspace(0, 30e6, 3001),
                         [lo for (lo, _hi), _ab in DAMAGE_FUNC]])
    assert np.array_equal(decay_ext(xs), decay(xs))
    assert np.array_equal(decay_ext(np.array([-5.0, -1e7])), np.array([-5.0, -1e7]))
    assert DECAY_KNEE == 4_000_000


def test_hp_cards_keep_raw_damage():
    """HP依存カードは減衰前の生ダメージで持ち、通常カードは減衰後で持つ。"""
    big = dict(_mika(), crit_min=9e6, crit_max=10e6, evade_rate=0)
    (dep, mix_hp), = _specs([big])
    assert dep and max(u.hi for u in mix_hp) == 10e6          # 減衰前のまま
    (dep2, mix_n), = _specs([dict(big, hp_dep=[])])
    assert not dep2 and max(u.hi for u in mix_n) == pytest.approx(float(decay(np.array([10e6]))[0]))


def test_hit_kinds_follow_the_multiplied_damage():
    hp = _hp()
    # HP0 では 4M 未満でも、満 HP の倍率 2 で 4M を超えうるなら d
    assert hit_kinds(_specs([_mika(0.5)]), hp) == ["d"]
    # 倍率込みでも屈曲点未満なら y (従来の積モデルのまま)
    assert hit_kinds(_specs([_mika(0.3)]), hp) == ["y"]
    assert hit_kinds(_specs([_other(), _mika()]), hp) == ["z", "z", "d"]
    # 倍率が 1 未満なら、生ダメージが 4M を超えていても減衰に掛からない
    weak = HPParams(H=100e6, H1=100e6, R0=0.5, R1=0.7)
    raw5m = dict(_mika(), crit_min=5.0e6, crit_max=5.5e6, normal_min=5.0e6, normal_max=5.5e6)
    assert hit_kinds(_specs([raw5m]), weak) == ["y"]
    assert has_decay(_specs([_mika()]), hp) and not has_decay(_specs([_mika(0.3)]), hp)


def test_dispatch_product_only_without_decay():
    hp = _hp()
    assert isinstance(build_dist_auto(_specs([_mika(0.3)] * 5), hp), ProductDist)
    assert isinstance(build_dist_auto(_specs([_mika()] * 5), hp), MixedDist)


def test_weak_multiplier_does_not_decay_raw_damage():
    """倍率 < 1 で倍率·x が屈曲点未満なら、生ダメージ > 4M でも減衰しない
    (旧モデルは HP0 時ダメージに先に減衰を掛けていたので過小評価していた)。"""
    hp = HPParams(H=100e6, H1=100e6, R0=0.5, R1=0.7)
    card = dict(_mika(), crit_min=5.0e6, crit_max=5.5e6, normal_min=5.0e6,
                normal_max=5.5e6, evade_rate=0, hits=4)
    specs = _specs([card])
    dist = build_dist_auto(specs, hp)
    assert isinstance(dist, ProductDist)
    mc = _mc(specs, hp, 400_000)
    for p in (0.1, 0.5, 0.9):
        q = float(np.quantile(mc, p))
        assert abs(float(dist.cdf(np.array([q]))[0]) - p) < 4e-3


def test_increment_boxes_are_exact_decay_split():
    """状態ごとの増分の箱分解が、生ダメージの一様を減衰に通した分布と一致する。"""
    hp = _hp()
    (_dep, mix), = _specs([_mika()])
    s = np.array([0.0, 30e6, 70e6])
    L, R, W = increment_boxes(mix, hp, s)
    assert np.allclose(W.sum(axis=0), 1.0)
    rng = np.random.default_rng(5)
    for j, sj in enumerate(s):
        mult = hp.beta * (hp.H1 - sj) + hp.R0
        comp = rng.choice(len(mix), size=400_000, p=[u.weight for u in mix])
        x = np.array([rng.uniform(mix[c].lo, mix[c].hi) for c in comp[:4000]])
        y = decay_ext(mult * x)
        # 箱混合の平均 = 厳密平均
        box_mean = float((W[:, j] * 0.5 * (L[:, j] + R[:, j])).sum())
        exact = sum(u.weight * float(np.mean(decay_ext(mult * np.linspace(u.lo, u.hi, 200001))))
                    for u in mix)
        assert box_mean == pytest.approx(exact, rel=1e-6)
        assert abs(float(y.mean()) - exact) / exact < 2e-2


# ---------------------------------------------------------------------------
# 分布 (build_dist_auto / build_mixed_dist) vs MC
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,cards", [
    ("pure", [_mika()] * 5),
    ("mixed", [_mika(), _other()] * 4 + [_mika()]),
    ("capped", [dict(_mika(2.2), evade_rate=0)] * 4),       # 満 HP 付近で上限に張り付く
])
def test_decayed_distribution_matches_mc(name, cards):
    hp = _hp()
    specs = _specs(cards)
    assert has_decay(specs, hp)
    dist = build_dist_auto(specs, hp)
    mc = _mc(specs, hp, 2_000_000, seed=11)
    se = mc.std() / math.sqrt(mc.size)
    assert abs(dist.mean - mc.mean()) < 4 * se, (dist.mean, mc.mean(), se)
    assert math.sqrt(dist.var) == pytest.approx(mc.std(), rel=5e-3)
    for p in (0.02, 0.1, 0.5, 0.9, 0.98):
        q = float(np.quantile(mc, p))
        assert abs(float(dist.cdf(np.array([q]))[0]) - p) < 1.5e-3, (name, p)


def test_decay_lowers_damage_versus_no_decay_model():
    """倍率 → 減衰の分布は、減衰を無視した積モデルより確率的に小さい。"""
    hp = _hp()
    specs = _specs([_mika()] * 5)
    dist = build_dist_auto(specs, hp)
    from app.backend.cos import build_product_dist, y_mixture
    nodecay = build_product_dist([y_mixture(m, hp.beta) for _f, m in specs], hp)
    xs = np.linspace(dist.mean - 2 * math.sqrt(dist.var), dist.mean + 2 * math.sqrt(dist.var), 9)
    assert np.all(dist.cdf(xs) >= nodecay.cdf(xs) - 1e-9)


@pytest.mark.parametrize("cards", [
    [_mika()] * 5,
    [_mika(), _other()] * 4 + [_mika()],
])
def test_decayed_tail_self_convergence(cards):
    hp = _hp()
    specs = _specs(cards)
    d0 = build_mixed_dist(specs, hp)
    xs = d0.mean + np.array([0.0, 1.0, 1.5, 2.0, 2.5]) * math.sqrt(d0.var)
    fine = build_mixed_dist(specs, hp, n_grid=48001)
    assert np.max(np.abs(d0.cdf(xs) - fine.cdf(xs))) < 1e-5
    assert d0.support_hi == mixed_support(specs, hp)[1]


def test_beta_zero_hp_hits_become_decayed_normal_hits():
    """β=0 (R1=R0): HP依存ヒットは通常ダメージ g(R0·x) へ退化する。"""
    hp = HPParams(H=100e6, H1=100e6, R0=1.5, R1=1.5)
    specs = normalize_specs(_specs([_mika()]), hp)
    (dep, mix), = specs
    assert not dep
    mean = sum(u.weight * 0.5 * (u.lo + u.hi) for u in mix)
    rng = np.random.default_rng(3)
    (_d, raw), = _specs([_mika()])
    comp = rng.choice(len(raw), size=500_000, p=[u.weight for u in raw])
    lo = np.array([u.lo for u in raw])[comp]
    hi = np.array([u.hi for u in raw])[comp]
    x = lo + (hi - lo) * rng.random(comp.size)
    assert mean == pytest.approx(float(decay_ext(1.5 * x).mean()), rel=2e-3)


# ---------------------------------------------------------------------------
# 回帰: 状態 0 の点質量 (先頭ヒットの miss) がアフィンカーネルで化けない
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cards", [
    [_mika(0.3), _other()],                     # y → z (旧実装で CDF 誤差 ~1.7%)
    [_mika(0.3), _other()] * 4 + [_mika(0.3)],  # 旧実装で ~1.4%
    [_mika(), _other()],                        # d → z
])
def test_leading_miss_atom_is_conserved(cards):
    hp = _hp()
    specs = _specs(cards)
    dist = build_dist_auto(specs, hp)
    mc = _mc(specs, hp, 2_000_000, seed=13)
    for p in (0.02, 0.05, 0.1, 0.5, 0.9):
        q = float(np.quantile(mc, p))
        assert abs(float(dist.cdf(np.array([q]))[0]) - p) < 1.5e-3, p


# ---------------------------------------------------------------------------
# 足切りライン最適化 (restart_mixed / restart_save) で d ブロックが回る
# ---------------------------------------------------------------------------
def _mc_policy(specs, hp, cps, gates, D, n, seed):
    rng = np.random.default_rng(seed)
    Hn = np.full(n, hp.H1)
    alive = np.ones(n, dtype=bool)
    pass_rates = []
    cp_at = {c: k for k, c in enumerate(cps)}
    for t, (is_hp, mix) in enumerate(specs, start=1):
        comp = rng.choice(len(mix), size=n, p=[u.weight for u in mix])
        lo = np.array([u.lo for u in mix])[comp]
        hi = np.array([u.hi for u in mix])[comp]
        x = lo + (hi - lo) * rng.random(n)
        Hn = Hn - (decay_ext((hp.beta * Hn + hp.R0) * x) if is_hp else x)
        if t in cp_at:
            alive &= (hp.H1 - Hn) >= gates[cp_at[t]]
            pass_rates.append(float(alive.mean()))
    return pass_rates, float((alive & ((hp.H1 - Hn) >= D)).mean())


def _restart_case():
    cards = [_mika(), _other(), _mika(), _other(), _mika(), _mika()]
    specs = _specs(cards)
    return specs, [3, 6]                         # ミカ+通常の後、2 発目ミカ+通常の後


def test_restart_mixed_with_decay_forward_matches_mc():
    hp = _hp()
    specs, cps = _restart_case()
    dist = build_dist_auto(specs, hp)
    D = dist.mean * 1.05
    gates = [dist.mean * 0.25, dist.mean * 0.55]
    res = restart_mixed.analyze_mixed(specs, hp, cps, 1.0, D, manual_gates=gates)
    mc_pass, mc_succ = _mc_policy(specs, hp, cps, gates, D, 600_000, 17)
    for k in range(len(cps)):
        assert abs(res["rows"][k]["pass_rate"] - mc_pass[k]) < 5e-3, k
    assert abs(res["success"] - mc_succ) < 5e-3


def test_restart_mixed_with_decay_optimizes():
    hp = _hp()
    specs, cps = _restart_case()
    D = build_dist_auto(specs, hp).mean * 1.1
    res = restart_mixed.analyze_mixed(specs, hp, cps, 1.0, D)
    assert res["throughput"] >= res["baseline"]["g"] * 0.999
    gates = [r["gate"] for r in res["rows"]]
    mc_pass, mc_succ = _mc_policy(specs, hp, cps, gates, D, 600_000, 19)
    assert abs(res["success"] - mc_succ) < 5e-3


def test_restart_save_with_decay_runs_and_saves_time():
    hp = _hp()
    specs, cps = _restart_case()
    D = build_dist_auto(specs, hp).mean * 1.1
    plain = restart_save.analyze_mixed(specs, hp, cps, [], 1.0, D)
    a = restart_mixed.analyze_mixed(specs, hp, cps, 1.0, D)
    assert plain["exp_time"] == pytest.approx(1.0 / a["g_star_dp"], rel=2e-3)
    saved = restart_save.analyze_mixed(specs, hp, cps, [3], 1.0, D)
    assert saved["exp_time"] <= plain["exp_time"] * (1 + 1e-6)


def test_block_starter_for_decay_block_matches_mc_from_state():
    """凸区切りの再開: 状態 s から d ブロックを 1 発適用した密度が MC と一致する。"""
    hp = _hp()
    specs = _specs([_mika()])
    (block,) = blocks_from_specs(specs, hp)
    assert block[0] == "d"
    st = restart_save._BlockStarter(block, hp)
    s = 40e6
    grid = np.linspace(0.0, 60e6, 24001)
    f = st.density(grid, s)
    assert np.trapezoid(f, grid) == pytest.approx(1.0, abs=1e-9)
    mean = np.trapezoid(f * grid, grid)
    sub = HPParams(H=hp.H, H1=hp.H1 - s, R0=hp.R0, R1=hp.R1)    # 現在 HP から再開
    mc = mc_mixed(specs, sub, 1_000_000, np.random.default_rng(23))
    assert mean - s == pytest.approx(mc.mean(), rel=2e-3)


def test_max_final_uses_decayed_step():
    """凸区切りの到達可能下限は減衰込みの最大ダメージで決まる。"""
    hp = _hp()
    specs, cps = _restart_case()
    sup_hi = mixed_support(specs, hp)[1]
    bounds, _ = restart_save._split_bounds(len(specs), cps)
    kinds = hit_kinds(specs, hp)
    seg_blocks = [blocks_from_specs(specs[bounds[i]:bounds[i + 1]], hp,
                                    kinds[bounds[i]:bounds[i + 1]])
                  for i in range(len(bounds) - 1)]
    be = restart_save._GridBackend(seg_blocks, specs, bounds, hp, float(sup_hi))
    assert be._max_final(0, 0.0) == pytest.approx(sup_hi, rel=1e-12)


# ---------------------------------------------------------------------------
# JS 移植 (assets/cos.js / simulation.js) との突き合わせ
# ---------------------------------------------------------------------------
_needs_node = pytest.mark.skipif(shutil.which("node") is None,
                                 reason="node が無いので JS 移植の検証をスキップ")


def _js(cards, xs, mc=0):
    req = {"cards": cards, "globalCrit": 0, "globalEvade": 0,
           "damageMode": "pre_decay", "hp": HP_DICT, "xs": list(map(float, xs)),
           "mc": mc}
    out = subprocess.run(["node", "tests/js/hp_check.js"], input=json.dumps(req),
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@_needs_node
@pytest.mark.parametrize("cards,kind", [
    ([_mika()] * 5, "mixed"),
    ([_mika(), _other()] * 4 + [_mika()], "mixed"),
    ([_mika(0.3), _other()] * 4 + [_mika(0.3)], "mixed"),
    ([_mika(0.3)] * 5, "product"),
])
def test_js_matches_python(cards, kind):
    hp = _hp()
    specs = _specs(cards)
    dist = build_dist_auto(specs, hp)
    if isinstance(dist, ProductDist):
        grid = np.linspace(0.0, dist.d_max, 40001)
        pdf = dist.pdf(grid)
        mean = float(np.trapezoid(grid * pdf, grid))
        sd = math.sqrt(float(np.trapezoid(grid * grid * pdf, grid)) - mean * mean)
    else:
        mean, sd = dist.mean, math.sqrt(dist.var)
    xs = mean + np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) * sd
    js = _js(cards, xs)
    assert js["kind"] == kind
    assert js["decayed"] == has_decay(specs, hp)
    assert js["mean"] == pytest.approx(mean, rel=1e-4)
    assert np.max(np.abs(np.array(js["cdf"]) - dist.cdf(xs))) < 1e-4


@_needs_node
def test_js_monte_carlo_applies_decay_after_multiplier():
    """simulation.js の MC (方式「モンテカルロ」) も倍率 → 減衰の順で回る。"""
    hp = _hp()
    cards = [_mika(), _other()] * 2 + [_mika()]
    dist = build_dist_auto(_specs(cards), hp)
    xs = [dist.mean]
    js = _js(cards, xs, mc=400_000)
    se = math.sqrt(dist.var / 400_000)
    assert abs(js["mcMean"] - dist.mean) < 5 * se


# ---------------------------------------------------------------------------
# UI 結線 (足切りライン最適化のコールバック)
# ---------------------------------------------------------------------------
_UI_PARAMS = ["crit_min", "crit_max", "normal_min", "normal_max", "hits",
              "crit_rate", "evade_rate", "enemies", "hp_dep"]


def _ui_run(cards, cps, D):
    from app.frontend import callbacks as cb
    ids, vals = [], []
    for i, c in enumerate(cards):
        for p in _UI_PARAMS:
            ids.append({"type": "param", "param": p, "index": i})
            v = c.get(p, 1 if p == "enemies" else None)
            vals.append(["on"] if (p == "hp_dep" and c["hp_dep"]) else v)
    order = list(range(len(cards)))
    keys = [0, *cps]
    return cb.run_restart(
        1, D, order, order, vals, ids,
        [f"c{i}" for i in order], [{"index": i} for i in order],
        cps, {str(k): 1.0 for k in keys}, {str(k): 100.0 for k in keys},
        [], 0, 0, "pre_decay", "on",
        HP_DICT["H"], HP_DICT["H1"], HP_DICT["R0"], HP_DICT["R1"], [], [])


@pytest.mark.parametrize("k,model,note", [
    (1.0, "mixed", "倍率→減衰"),        # 減衰域に届く → 全 HP依存でもグリッド DP
    (0.3, "product", "積モデル"),        # 届かない → 従来どおり積モデル COS
])
def test_ui_all_hp_routes_by_decay(k, model, note):
    from app.frontend import callbacks as cb
    cards = [dict(_mika(k), evade_rate=0, hits=2) for _ in range(4)]
    D = float(_mc(_specs(cards), _hp(), 200_000).mean()) * 1.05
    _fig, summary, cfg, _sliders = _ui_run(cards, [2, 4], D)
    assert cfg is not None, summary
    assert cfg["model"] == model
    assert note in str(summary)
    # 手動調整 (スライダー) の再評価も同じモデルで通る
    slider_ids = [{"type": "restart-gate-slider", "index": m} for m in [2, 4]]
    values = [int(round(cfg["D"] - g)) for g in cfg["opt_gates"]]
    fig, info = cb.update_restart_interactive(values, slider_ids, cfg)
    assert "⚠" not in str(info)
