"""混在モデル (HP依存ダメージ + 通常ダメージが同一ターゲットに混在) の分布計算。

理論は docs/mixed.md。1 Hit の作用は HP のアフィン写像
    HP依存: H̃ → H̃·Y   (Y = 1 - β x, シフト座標 H̃ = H + R0/β)
    通常:   H̃ → H̃ - z
であり、累積ダメージ D = H̃₁ - H̃_fin は 1 次元 Markov 状態 s = D_t を持つ。
平行移動とスカラー倍は非可換 (アフィン群) なので 1 次元の COS では閉じず
(docs/mixed.md §5)、グリッド DP に落とす (§6.2)。ただしヒット単位ではなく
**同型連続ブロック単位** で更新する (§6.1(c) の効率化):

  - 通常ブロック: 増分分布 = 和モデル (build_sum_dist, 特性関数は厳密)
  - HP依存ブロック: 状態写像 s' = π s + H̃₁(1 - π), π = ΠY はブロック積
    (ln π の分布は積モデルの COS で厳密)

各ブロックの厳密 CDF の連続部をグリッド解像度に合わせた等間隔セルで離散化し、
純原子部 (全ヒット miss 等) は厳密位置の点ノードのまま合わせたアフィンカーネル
{(a_i, c_i, w_i): s' = a_i s + c_i} を密度/価値関数に適用する。更新回数は
ヒット数ではなくブロック数で済み、補間誤差の蓄積も同様に減る。既定解像度は
裾確率 (カットオフ率) の絶対誤差 ~1e-6 台を満たすよう検証済み (tests/test_mixed.py
の準厳密リファレンス・自己収束テスト)。

平均・分散はモーメント再帰 m_p(t+1) = Σ_j C(p,j) E[a^j b^(p-j)] m_j(t) で
厳密に計算できる (§6.3 の効率化、検証基準)。

**倍率 → 減衰の順 (docs/mixed.md §7)**: ゲームでは HP 倍率を掛けた後の 1 Hit に
減衰が掛かる (実ダメージ g(倍率(s)·x))。HP依存ヒットの x は減衰前の基礎ダメージで
持ち、倍率·x が減衰の第 1 屈曲点 (4,000,000) を超えうるヒットだけを第 3 の
ブロック種 "d" として 1 発ずつ扱う。d ヒットの写像 s' = s + g(倍率(s)·x) は
アフィンでないが、状態 s を固定すると増分は「成分 × 減衰区間」の一様箱の混合に
厳密に分解できるので、前向きは箱の三角基底射影 (質量保存、O(グリッド))、
後ろ向きは区分線形な価値関数の箱平均 (厳密) で伝播する。減衰に掛からない
ヒットは従来どおり y (アフィン/積) のまま、全ヒットが該当しなければ従来と同一。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from app.backend.cos import (
    _SEG_A,
    _SEG_B,
    _SEG_X,
    DECAY_KNEE,
    HPParams,
    Uniform,
    _atom_step_cdf,
    _decay_scalar,
    build_product_dist,
    build_sum_dist,
    decay_ext,
    expand_card_to_hit_mixture,
    expand_card_to_raw_mixture,
    split_uniform_through_decay,
    support_bounds_hits,
    y_mixture,
    y_raw_moment,
)

# グリッド解像度の既定値 (裾確率 ~1e-5 を満たすよう検証済み: tests/test_mixed.py)
# 下限 6001: 交互配置 + miss 原子の裾で収束値との差 ~3e-6 (4001 だと ~5e-6 で余裕が無い)
_GRID_N_MIN = 6001
_GRID_N_MAX = 32001
_NODES_MIN = 33
_NODES_MAX = 4096
_CELL_FACTOR = 1.0            # セル幅 ≈ _CELL_FACTOR × グリッド刻み (前向き既定)
_WINDOW_SIGMA = 13.0          # 分布ウィンドウ [mean ± 13σ] (COS の L=12 と同水準)
# d ヒット (減衰あり) を含むときは閉形式のモーメントが無いので、台全体の粗い
# グリッドで 1 度 DP してから窓を決める。
_COARSE_N_MIN = 2001
_COARSE_N_MAX = 8001
_POINT_TOL = 1e-9             # 箱幅がこれ × グリッド刻み以下なら点質量として扱う


# ---------------------------------------------------------------------------
# カード → ヒット仕様 (HP依存フラグ + 混合)
# ---------------------------------------------------------------------------
def card_is_hp_dep(card: dict) -> bool:
    """カードの「HP依存」フラグを正規化する。

    Checklist の value (list)・bool・int のいずれでも受け、キーが無い場合は
    True (従来の hp_mode=on = 全カード HP依存 と後方互換)。"""
    v = card.get("hp_dep", True)
    if v is None:
        return True
    if isinstance(v, (list, tuple)):
        return len(v) > 0
    return bool(v)


def hit_specs_from_cards(
    cards: list[dict], global_crit: float, global_evade: float, damage_mode: str,
) -> list[tuple[bool, list[Uniform]]]:
    """全カードを (HP依存フラグ, 1Hit の一様混合) の列に展開する。
    build_hit_mixtures と同じ展開 (敵の数は掛けない) + フラグ付き。

    通常カードは減衰後の混合、HP依存カードは **減衰前** の基礎ダメージ混合を持つ
    (倍率を掛けた後に減衰するため。expand_card_to_raw_mixture)。"""
    specs: list[tuple[bool, list[Uniform]]] = []
    for c in cards:
        dep = card_is_hp_dep(c)
        expand = expand_card_to_raw_mixture if dep else expand_card_to_hit_mixture
        mix = expand(c, global_crit, global_evade, damage_mode)
        hits = int(c.get("hits") or 1)
        specs.extend([(dep, mix)] * hits)
    return specs


def scale_mixture(mix: list[Uniform], k: float) -> list[Uniform]:
    """混合を k 倍にスケールする。"""
    return [Uniform(u.weight, u.lo * k, u.hi * k) for u in mix]


def decayed_scaled_mixture(mix: list[Uniform], k: float) -> list[Uniform]:
    """減衰前の混合を k 倍してから減衰に通した (減衰後の) 混合。

    β=0 (R1=R0) の退化で、HP依存ヒットを倍率一定 R0 の通常ヒット g(R0·x) に
    変換するのに使う。負の生ダメージ (病的な負倍率) は減衰を恒等で通す。"""
    out: list[Uniform] = []
    for u in mix:
        lo, hi = sorted((u.lo * k, u.hi * k))
        if hi <= lo:
            y = float(decay_ext(lo))
            out.append(Uniform(u.weight, y, y))
        elif lo < 0.0:
            out.append(Uniform(u.weight, lo, hi))
        else:
            out.extend(Uniform(u.weight * w, a, b)
                       for w, a, b in split_uniform_through_decay(lo, hi))
    return out


# ---------------------------------------------------------------------------
# HP依存ヒットの状態写像 (倍率 → 減衰) とヒット種別
# ---------------------------------------------------------------------------
def hp_multiplier(s, hp: HPParams):
    """累積ダメージ s (= H₁ - 現在HP) での倍率 β(H₁ - s) + R0。"""
    return hp.beta * (hp.H1 - s) + hp.R0


def _g(u: float) -> float:
    """減衰関数 (スカラー)。u < 第 1 屈曲点 は恒等 (負も恒等に延長)。"""
    return u if u < DECAY_KNEE else _decay_scalar(u)


def hp_step(x: float, s: float, hp: HPParams) -> float:
    """HP依存ヒット 1 発の状態写像 φ_x(s) = s + g(倍率(s)·x)。

    φ は s について単調増加 (φ' = 1 - βx·g' > 0、βx < 1 のもと)、x について
    倍率の符号の向きに単調なので、区間演算は端点 4 通りで閉じる。"""
    return s + _g(hp_multiplier(s, hp) * x)


def _state_pass(specs, hp: HPParams | None):
    """状態 (累積ダメージ) の厳密な範囲を先頭から区間演算で追い、各ヒットの種別を返す。

    Returns (kinds, pre_ranges, (lo, hi)):
      kinds[i]      : "z" 通常 / "y" HP依存で減衰に掛からない / "d" 掛かりうる
      pre_ranges[i] : ヒット i 直前の状態範囲
      (lo, hi)      : 全ヒット後の範囲 (= 累積ダメージの台)
    y と判定したヒットは倍率·x が全状態で屈曲点以下なので g は恒等で、従来の
    アフィン写像 (Y = 1 - βx) と厳密に一致する。"""
    lo = hi = 0.0
    kinds: list[str] = []
    pre: list[tuple[float, float]] = []
    for is_hp, mix in specs:
        pre.append((lo, hi))
        x_lo = min(u.lo for u in mix)
        x_hi = max(u.hi for u in mix)
        if not is_hp:
            kinds.append("z")
            lo, hi = lo + x_lo, hi + x_hi
            continue
        ms = (hp_multiplier(lo, hp), hp_multiplier(hi, hp))
        u_max = max(m * x for m in ms for x in (x_lo, x_hi))
        kinds.append("d" if u_max > DECAY_KNEE else "y")
        cands = [hp_step(x, st, hp) for x in (x_lo, x_hi) for st in (lo, hi)]
        lo, hi = min(cands), max(cands)
    return kinds, pre, (lo, hi)


def hit_kinds(specs, hp: HPParams | None) -> list[str]:
    """各ヒットの種別 ("z" / "y" / "d")。状態 0 (戦闘開始) から始まる列を前提とする。"""
    return _state_pass(specs, hp)[0]


def has_decay(specs, hp: HPParams | None) -> bool:
    """倍率を掛けた後に減衰が掛かりうる HP依存ヒットがあるか (あれば積モデル不可)。"""
    return "d" in hit_kinds(specs, hp)


# ---------------------------------------------------------------------------
# ブロック分割
# ---------------------------------------------------------------------------
def blocks_from_specs(
    specs: list[tuple[bool, list[Uniform]]], hp: HPParams | None,
    kinds: list[str] | None = None,
) -> list[tuple[str, list[list[Uniform]]]]:
    """ヒット列を同型連続ブロックへ。

    ("z", [減衰後の damage 混合...]) / ("y", [Y 混合...]) /
    ("d", [減衰前の x 混合]) (d は状態依存の非線形写像なので 1 発ずつ)。

    kinds は hit_kinds の結果。列が戦闘の途中から始まる (チェックポイントで
    切ったセグメント) 場合は、全体で求めた kinds を同じ範囲で切って渡すこと
    (省略時はこの列を状態 0 から始まるとみなして判定する)。"""
    if kinds is None:
        kinds = hit_kinds(specs, hp)
    blocks: list[tuple[str, list[list[Uniform]]]] = []
    for (_is_hp, mix), kind in zip(specs, kinds):
        if kind == "d":
            blocks.append(("d", [mix]))
            continue
        m = y_mixture(mix, hp.beta) if kind == "y" else mix
        if blocks and blocks[-1][0] == kind:
            blocks[-1][1].append(m)
        else:
            blocks.append((kind, [m]))
    return blocks


# ---------------------------------------------------------------------------
# 厳密モーメント (再帰) と台 (区間演算)
# ---------------------------------------------------------------------------
def _mix_moments12(mix: list[Uniform]) -> tuple[float, float]:
    """混合の (E[X], E[X²])。"""
    m1 = m2 = 0.0
    for u in mix:
        c, h = u.center, u.half_width
        m1 += u.weight * c
        m2 += u.weight * (c * c + h * h / 3.0)
    return m1, m2


def mixed_moments(specs, hp: HPParams) -> tuple[float, float]:
    """累積ダメージ D の厳密な (平均, 分散)。H̃ のモーメント再帰による。

    減衰が掛かりうる HP依存ヒット (d) があると写像がアフィンでなく閉形式が無い
    ので ValueError (build_mixed_dist はグリッド密度から求める)。"""
    if has_decay(specs, hp):
        raise ValueError("減衰が掛かりうる HP依存ヒットを含むため閉形式のモーメントは無い")
    Htil = hp.Htil
    m1, m2 = Htil, Htil * Htil
    for is_hp, mix in specs:
        if is_hp:
            ym = y_mixture(mix, hp.beta)
            m1 *= y_raw_moment(ym, 1)
            m2 *= y_raw_moment(ym, 2)
        else:
            z1, z2 = _mix_moments12(mix)
            m2 = m2 - 2.0 * z1 * m1 + z2
            m1 = m1 - z1
    mean = Htil - m1
    var = max(m2 - m1 * m1, 0.0)
    return mean, var


def mixed_support(specs, hp: HPParams) -> tuple[float, float]:
    """累積ダメージ D の厳密な台 [lo, hi] (状態写像の区間演算)。β の符号によらず、
    倍率 → 減衰の順の d ヒットも含めて厳密。"""
    return _state_pass(specs, hp)[2]


# ---------------------------------------------------------------------------
# d ヒット (倍率 → 減衰): 状態ごとの増分 = 一様箱の混合
# ---------------------------------------------------------------------------
def increment_boxes(mix: list[Uniform], hp: HPParams, s) -> tuple[np.ndarray, ...]:
    """状態 s (配列) で HP依存ヒット 1 発が与える増分 δ = g(倍率(s)·x) の分布。

    x の各一様成分を倍率でスケールした生ダメージ u = 倍率·x の一様分布を、減衰の
    区分線形区間ごとに切ると、各区間で δ = a_k u + b_k はまた一様になる。
    よって増分は「成分 × 減衰区間」の一様箱の混合として **厳密** に書ける。

    Returns (L, R, W) 各 shape (箱数, s.size)。W は状態ごとに和 1。
    L == R は点質量 (miss、上限張り付き、倍率 0)。"""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    M = hp_multiplier(s, hp)
    nseg = _SEG_X.size
    Ls, Rs, Ws = [], [], []
    for u in mix:
        a, b = M * u.lo, M * u.hi
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        width = hi - lo
        if u.hi <= u.lo or not np.any(width > 0):
            d = decay_ext(lo)
            Ls.append(d)
            Rs.append(d)
            Ws.append(np.full_like(s, u.weight))
            continue
        safe = np.where(width > 0, width, 1.0)
        for k in range(nseg):
            e_lo = -np.inf if k == 0 else _SEG_X[k]
            e_hi = np.inf if k == nseg - 1 else _SEG_X[k + 1]
            p = np.maximum(lo, e_lo)
            q = np.minimum(hi, e_hi)
            frac = np.where(width > 0, np.clip((q - p) / safe, 0.0, None),
                            ((lo >= e_lo) & (lo < e_hi)).astype(float))
            if not np.any(frac > 0):
                continue
            Ls.append(_SEG_A[k] * p + _SEG_B[k])
            Rs.append(_SEG_A[k] * np.maximum(p, q) + _SEG_B[k])
            Ws.append(u.weight * frac)
    return np.array(Ls), np.array(Rs), np.array(Ws)


def _trap_weights(n: int, step: float) -> np.ndarray:
    """台形則の格子重み (密度 ↔ ノード質量の変換)。"""
    w = np.full(n, step)
    w[0] = w[-1] = 0.5 * step
    return w


def deposit_boxes(n: int, g0: float, step: float, lo, hi, mass) -> np.ndarray:
    """一様箱 [lo, hi] (質量 mass) の集まりを三角 (hat) 基底へ射影した **ノード質量**。

    ノード j の質量 = mass·∫ 箱の一様密度 · Λ((t - t_j)/Δ) dt (Λ は面積 1 の三角)。
    Λ は 1 の分割なので、グリッド内の箱について質量を厳密に保存し、1 次モーメント
    も保つ (線形 2 点分配 _deposit の箱版)。箱の端 e の寄与は三角の CDF で、
    ノード j0 = ⌊(e-g0)/Δ⌋ に (1-θ)²/2、j0+1 に 1-θ²/2、それより右は 1 になる
    ので、差分配列 + 累積和で O(箱数 + n)。点 (幅 ≤ _POINT_TOL·Δ) は線形 2 点分配。
    密度にするには _trap_weights で割る。"""
    lo = np.asarray(lo, dtype=float).ravel()
    hi = np.asarray(hi, dtype=float).ravel()
    mass = np.asarray(mass, dtype=float).ravel()
    keep = mass != 0.0
    lo, hi, mass = lo[keep], hi[keep], mass[keep]
    node = np.zeros(n)
    if mass.size == 0:
        return node
    width = hi - lo
    pt = width <= _POINT_TOL * step
    if pt.any():
        x = np.clip((0.5 * (lo[pt] + hi[pt]) - g0) / step, 0.0, n - 1.0)
        i = np.minimum(np.floor(x).astype(np.int64), n - 2)
        t = x - i
        m = mass[pt]
        node += np.bincount(i, weights=m * (1.0 - t), minlength=n)[:n]
        node += np.bincount(i + 1, weights=m * t, minlength=n)[:n]
    bx = ~pt
    if bx.any():
        hv = mass[bx] / width[bx] * step           # 高さ × Δ (ノード質量の尺度)
        diff = np.zeros(n + 1)
        for e, sgn in ((lo[bx], 1.0), (hi[bx], -1.0)):
            x = (e - g0) / step
            j0f = np.floor(x)
            th = x - j0f
            j0 = j0f.astype(np.int64)
            v = sgn * hv
            for off, val in ((0, 0.5 * (1.0 - th) ** 2), (1, 1.0 - 0.5 * th * th)):
                idx = j0 + off
                ok = (idx >= 0) & (idx < n)
                node += np.bincount(idx[ok], weights=v[ok] * val[ok], minlength=n)[:n]
            start = np.clip(j0 + 2, 0, n)
            diff += np.bincount(start, weights=v, minlength=n + 1)[:n + 1]
        node += np.cumsum(diff[:n])
    return node


def _box_mean(V: np.ndarray, grid: np.ndarray, lo: np.ndarray,
              hi: np.ndarray) -> np.ndarray:
    """区分線形 (格子補間) な V の箱 [lo, hi] 上の平均 (厳密)。グリッド外は端値で
    定数延長 (kernel_backward の np.interp と同じ飽和)。点は補間値。"""
    n = grid.size
    step = grid[1] - grid[0]
    g0, g1 = grid[0], grid[-1]
    cum = np.zeros(n)
    cum[1:] = np.cumsum(0.5 * (V[:-1] + V[1:]) * step)

    def integral(x):
        xc = np.clip(x, g0, g1)
        i = np.clip(np.floor((xc - g0) / step).astype(np.int64), 0, n - 2)
        tau = xc - (g0 + i * step)
        val = cum[i] + V[i] * tau + 0.5 * (V[i + 1] - V[i]) * tau * tau / step
        return val + V[0] * np.minimum(x - g0, 0.0) + V[-1] * np.maximum(x - g1, 0.0)

    width = hi - lo
    pt = width <= _POINT_TOL * step
    out = np.empty_like(lo, dtype=float)
    if pt.any():
        out[pt] = np.interp(0.5 * (lo[pt] + hi[pt]), grid, V)
    if (~pt).any():
        out[~pt] = (integral(hi[~pt]) - integral(lo[~pt])) / width[~pt]
    return out


@dataclass
class DecayKernel:
    """d ヒット (倍率 → 減衰) 1 発のカーネル。s' = s + g(倍率(s)·x)、x は減衰前。

    アフィンカーネル (a, c, w) と同じ 3 操作 (前向き・後ろ向き・評価点の前計算) を
    increment_boxes の厳密な箱分解で実装する。ノード離散化が要らないので
    グリッド刻みにもセル幅にも依らない。"""
    mix: list[Uniform]
    hp: HPParams

    def __post_init__(self):
        beta = self.hp.beta
        x_hi = max(u.hi for u in self.mix)
        if beta > 0 and not (beta * x_hi < 1.0):
            raise ValueError(f"β x ≥ 1 となり Y≤0 (x_hi={x_hi}, β={beta})。HPが負になる設定。")

    def geometry(self, grid: np.ndarray):
        """後ろ向きの評価箱 (s+L, s+R, W) を (箱, グリッド) 行列で前計算する。"""
        L, R, W = increment_boxes(self.mix, self.hp, grid)
        return grid[None, :] + L, grid[None, :] + R, W

    def backward(self, V: np.ndarray, grid: np.ndarray, geom=None) -> np.ndarray:
        lo, hi, W = geom if geom is not None else self.geometry(grid)
        means = _box_mean(V, grid, lo.ravel(), hi.ravel()).reshape(lo.shape)
        return (W * means).sum(axis=0)

    def forward(self, f: np.ndarray, grid: np.ndarray) -> np.ndarray:
        """密度 f の各格子点を点質量 (台形重み) とみなし、増分の箱を射影して足す。"""
        n = grid.size
        step = grid[1] - grid[0]
        tw = _trap_weights(n, step)
        src = f * tw
        L, R, W = increment_boxes(self.mix, self.hp, grid)
        node = deposit_boxes(n, grid[0], step, grid[None, :] + L,
                             grid[None, :] + R, W * src[None, :])
        return node / tw

    def start_density(self, grid: np.ndarray, s: float) -> np.ndarray:
        """状態 s (点) から 1 発適用した密度 (箱の厳密な射影)。"""
        n = grid.size
        step = grid[1] - grid[0]
        L, R, W = increment_boxes(self.mix, self.hp, np.array([float(s)]))
        node = deposit_boxes(n, grid[0], step, s + L, s + R, W)
        return node / _trap_weights(n, step)


def block_width(block, hp: HPParams) -> float:
    """ブロック増分のダメージ規模 (前向きグリッドの解像度決定用)。

    d ブロックは倍率が両端 (戦闘開始・HP 0) のときの減衰後の幅の大きいほう。"""
    kind, mixes = block
    if kind == "z":
        lo = sum(min(u.lo for u in m) for m in mixes)
        hi = sum(max(u.hi for u in m) for m in mixes)
        return hi - lo
    if kind == "d":
        mix = mixes[0]
        x_lo = min(u.lo for u in mix)
        x_hi = max(u.hi for u in mix)
        return max(abs(_g(m * x_hi) - _g(m * x_lo))
                   for m in (hp_multiplier(0.0, hp), hp.R0))
    lo = sum(math.log(min(u.lo for u in m)) for m in mixes)
    hi = sum(math.log(max(u.hi for u in m)) for m in mixes)
    return abs(hp.Htil) * abs(math.exp(hi) - math.exp(lo))


# ---------------------------------------------------------------------------
# ブロックのアフィンカーネル {(a_i, c_i, w_i)} : s' = a_i s + c_i
# ---------------------------------------------------------------------------
def _eval_chunked(fn, xs: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """COS 系列の CDF/PDF 評価を分割して呼ぶ (点数×項数の一時配列を抑える)。"""
    if xs.size <= chunk:
        return fn(xs)
    return np.concatenate([fn(xs[i:i + chunk]) for i in range(0, xs.size, chunk)])


def _cdf_nodes(edge_cdf: np.ndarray, edges: np.ndarray,
               total: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """セル境界の連続部 CDF から (セル中点, セル質量) のノード列。

    total は連続部の全質量 (原子分離後は 1 - 原子質量)。質量 0 のセルは除去。
    正規化はしない (呼び出し側で原子と合算してから行う)。"""
    mids = 0.5 * (edges[:-1] + edges[1:])
    if total <= 1e-14:
        return mids[:0], np.empty(0)
    F = np.clip(np.asarray(edge_cdf, dtype=float), 0.0, total)
    F = np.maximum.accumulate(F)
    F[0], F[-1] = 0.0, total
    w = np.diff(F)
    keep = w > 1e-16
    return mids[keep], w[keep]


def _cdf_cells(edge_cdf: np.ndarray, edges: np.ndarray,
               total: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """_cdf_nodes と同じセル離散化を (セル左端, セル右端, セル質量) で返す。"""
    if total <= 1e-14:
        return edges[:0], edges[:0], np.empty(0)
    F = np.clip(np.asarray(edge_cdf, dtype=float), 0.0, total)
    F = np.maximum.accumulate(F)
    F[0], F[-1] = 0.0, total
    w = np.diff(F)
    keep = w > 1e-16
    return edges[:-1][keep], edges[1:][keep], w[keep]


class AffineKernel(tuple):
    """アフィンカーネル (a, c, w) (s' = a_i s + c_i)。タプルとして従来どおり展開できる。

    ends = (a1, c1, a2, c2) は各ノードが代表するセルの両端の写像
    (e(s) = a s + c、点ノードは両端が一致)。前向きで状態 0 の点質量を押し出すとき、
    ノード中点の櫛ではなくセルの一様箱として撒くのに使う (粗いグリッドでの精度)。"""

    def __new__(cls, a, c, w, ends=None):
        obj = super().__new__(cls, (np.asarray(a, dtype=float),
                                    np.asarray(c, dtype=float),
                                    np.asarray(w, dtype=float)))
        obj.ends = ends
        return obj


def _point_kernel(a: float, c: float) -> AffineKernel:
    A, C = np.array([a]), np.array([c])
    return AffineKernel(A, C, np.array([1.0]), (A, C, A, C))


def _n_nodes(feature_width: float, grid_step: float,
             cell_factor: float = _CELL_FACTOR) -> int:
    """ブロック範囲 (ダメージ規模) をセル幅 ≈ cell_factor×グリッド刻みで解像する
    ノード数。"""
    if not (feature_width > 0) or not (grid_step > 0):
        return _NODES_MIN
    return int(np.clip(math.ceil(feature_width / (cell_factor * grid_step)),
                       _NODES_MIN, _NODES_MAX))


def block_kernel(block, hp: HPParams, grid_step: float,
                 cell_factor: float = _CELL_FACTOR):
    """ブロックのアフィンカーネル (a, c, w) を返す。

    z ブロック: 増分 T の厳密 CDF (SumDist) の連続部をセル離散化。a=1, c=T ノード。
    y ブロック: ブロック積 π = ΠY。ln π の厳密 CDF (積モデル COS) の連続部を
                セル離散化し、s' = π s + H̃₁(1-π) より a=π, c=H̃₁(1-π)。
    純原子部 (全ヒット miss 等) はセルに吸収せず、厳密位置の点ノードとして
    別途持つ (裾確率 1e-5 精度のため位置量子化を避ける)。
    d ブロックは非線形なので DecayKernel (箱分解) を返す。"""
    kind, mixes = block
    if kind == "d":
        return DecayKernel(mixes[0], hp)
    Htil = hp.Htil if hp is not None else 0.0
    if kind == "z":
        lo = sum(min(u.lo for u in m) for m in mixes)
        hi = sum(max(u.hi for u in m) for m in mixes)
        if hi - lo <= 1e-9:
            return _point_kernel(1.0, 0.5 * (lo + hi))
        dist = build_sum_dist(mixes)
        n = _n_nodes(hi - lo, grid_step, cell_factor)
        edges = np.linspace(lo, hi, n + 1)
        F = _eval_chunked(dist.cdf, edges)
        atom_mass = 0.0
        if dist.av is not None:
            atom_mass = float(dist.ap.sum())
            F = F - _atom_step_cdf(dist.av, dist.ap, edges)
        e1, e2, w = _cdf_cells(F, edges, total=1.0 - atom_mass)
        if dist.av is not None:
            av = np.asarray(dist.av, dtype=float)
            e1, e2 = np.concatenate([e1, av]), np.concatenate([e2, av])
            w = np.concatenate([w, np.asarray(dist.ap, dtype=float)])
        ones = np.ones_like(e1)
        return AffineKernel(ones, 0.5 * (e1 + e2), w / w.sum(), (ones, e1, ones, e2))
    # y ブロック
    A, B = support_bounds_hits(mixes)
    dmg_scale = abs(Htil) * abs(math.exp(B) - math.exp(A))
    if dmg_scale <= 1e-9 or B - A <= 1e-12:
        pi = math.exp(0.5 * (A + B))
        return _point_kernel(pi, Htil * (1.0 - pi))
    pd = build_product_dist(mixes, hp)
    n = _n_nodes(dmg_scale, grid_step, cell_factor)
    edges = np.linspace(A, B, n + 1)
    F = _eval_chunked(pd._cdf_S, edges)       # 原子込み → 階段を引いて連続部のみに
    atom_mass = 0.0
    if pd.av is not None:
        atom_mass = float(pd.ap.sum())
        F = F - _atom_step_cdf(pd.av, pd.ap, edges)
    e1, e2, w = _cdf_cells(F, edges, total=1.0 - atom_mass)
    if pd.av is not None:
        av = np.asarray(pd.av, dtype=float)
        e1, e2 = np.concatenate([e1, av]), np.concatenate([e2, av])
        w = np.concatenate([w, np.asarray(pd.ap, dtype=float)])
    pi = np.exp(0.5 * (e1 + e2))
    p1, p2 = np.exp(e1), np.exp(e2)
    return AffineKernel(pi, Htil * (1.0 - pi), w / w.sum(),
                        (p1, Htil * (1.0 - p1), p2, Htil * (1.0 - p2)))


# ---------------------------------------------------------------------------
# カーネル適用 (前向き密度 / 後ろ向き期待値)
# ---------------------------------------------------------------------------
def kernel_forward(f: np.ndarray, grid: np.ndarray, kernel) -> np.ndarray:
    """密度 f にブロックカーネルを畳み込む: f'(t) = Σ_i (w_i/a_i) f((t-c_i)/a_i)。"""
    if isinstance(kernel, DecayKernel):
        return kernel.forward(f, grid)
    a, c, w = kernel
    # 左端ノードの半セル質量 (状態 0 の点質量 = ここまで全 miss 等) は、補間で引くと
    # 端の外側が 0 扱いになり、シフトの端数次第で質量が 0〜2 倍に化ける。
    # 端だけは押し出し (各ノードのセルを一様箱として三角基底へ射影)、残りを
    # 従来どおり補間で引く。
    n = grid.size
    step = grid[1] - grid[0]
    m0 = 0.5 * step * float(f[0])
    g = f
    if m0 != 0.0:
        g = f.copy()
        g[0] = 0.0
    out = np.zeros_like(f)
    for ai, ci, wi in zip(a, c, w):
        out += (wi / ai) * np.interp((grid - ci) / ai, grid, g, left=0.0, right=0.0)
    if m0 != 0.0:
        ends = getattr(kernel, "ends", None)
        if ends is None:
            e1 = e2 = np.asarray(a) * grid[0] + np.asarray(c)
        else:
            a1, c1, a2, c2 = ends
            e1, e2 = a1 * grid[0] + c1, a2 * grid[0] + c2
        out += deposit_boxes(n, grid[0], step, np.minimum(e1, e2), np.maximum(e1, e2),
                             np.asarray(w) * m0) / _trap_weights(n, step)
    return out


def kernel_backward(V: np.ndarray, grid: np.ndarray, kernel,
                    positions: np.ndarray | None = None) -> np.ndarray:
    """価値関数の期待値 E[V(s')] (s) = Σ_i w_i V(a_i s + c_i)。

    positions は kernel_positions で前計算した評価点 (Dinkelbach 反復での再利用)。
    グリッド外は端値に飽和 (V は単調で外側は定数)。"""
    if isinstance(kernel, DecayKernel):
        return kernel.backward(V, grid, positions)
    a, c, w = kernel
    if positions is None:
        positions = kernel_positions(grid, kernel)
    vals = np.interp(positions.ravel(), grid, V).reshape(positions.shape)
    return w @ vals


def kernel_positions(grid: np.ndarray, kernel) -> np.ndarray:
    """後ろ向き E-step の評価点 a_i·s + c_i を (ノード, グリッド) 行列で前計算する。
    DecayKernel では評価箱 (s+L, s+R, W)。"""
    if isinstance(kernel, DecayKernel):
        return kernel.geometry(grid)
    a, c, _w = kernel
    return a[:, None] * grid[None, :] + c[:, None]


# ---------------------------------------------------------------------------
# 前向き密度の初期化 (最初のブロックは厳密 pdf + 原子で立ち上げる)
# ---------------------------------------------------------------------------
def _deposit(f: np.ndarray, grid: np.ndarray, pos: float, mass: float) -> None:
    """点質量を隣接 2 格子点へ線形分配して密度へ足す (台形積分で質量保存)。"""
    n = grid.size
    step = grid[1] - grid[0]
    if pos <= grid[0]:
        f[0] += mass / (0.5 * step)
        return
    if pos >= grid[-1]:
        f[-1] += mass / (0.5 * step)
        return
    x = (pos - grid[0]) / step
    i = min(int(x), n - 2)
    t = x - i
    for j, share in ((i, mass * (1.0 - t)), (i + 1, mass * t)):
        weight = 0.5 * step if j in (0, n - 1) else step
        f[j] += share / weight
    return


def density_from_cdf(cdf_cont, grid: np.ndarray) -> np.ndarray:
    """連続部の CDF (ベクトル関数) をグリッドの双対セル [t_j ± Δ/2] の質量へ射影した密度。

    pdf を格子点で標本化すると、不連続な密度 (1 Hit だけ当たって残りは miss、の箱
    など) で COS の Gibbs 振動を拾い、負部分の 0 クリップと合わせて質量が 1e-4 程度
    ずれる。CDF の差分なら質量を保存し、振動も積分で均される。左端より左の質量は
    左端ノードへ、右端より右は捨てる (窓の外)。"""
    n = grid.size
    step = grid[1] - grid[0]
    mids = grid[:-1] + 0.5 * step
    Fm = _eval_chunked(cdf_cont, mids)
    F_end = float(np.asarray(cdf_cont(np.array([grid[-1]])), dtype=float)[0])
    Fe = np.maximum.accumulate(np.concatenate([[0.0], Fm, [F_end]]))
    return np.diff(Fe) / _trap_weights(n, step)


def first_block_density(block, hp: HPParams, grid: np.ndarray) -> np.ndarray:
    """状態 0 から最初のブロックを適用した後の密度 (厳密 CDF のセル射影 + 原子デポジット)。"""
    kind, mixes = block
    if kind == "d":
        return DecayKernel(mixes[0], hp).start_density(grid, 0.0)
    f = np.zeros_like(grid)
    if kind == "z":
        lo = sum(min(u.lo for u in m) for m in mixes)
        hi = sum(max(u.hi for u in m) for m in mixes)
        if hi - lo <= 1e-9:
            _deposit(f, grid, 0.5 * (lo + hi), 1.0)
            return f
        dist = build_sum_dist(mixes)
        if dist.av is None:
            f += density_from_cdf(dist.cdf, grid)
        else:
            av, ap = dist.av, dist.ap
            f += density_from_cdf(lambda x: dist.cdf(x) - _atom_step_cdf(av, ap, x), grid)
            for v, p in zip(av, ap):
                _deposit(f, grid, float(v), float(p))
        return f
    Htil = hp.Htil
    A, B = support_bounds_hits(mixes)
    if abs(Htil) * abs(math.exp(B) - math.exp(A)) <= 1e-9 or B - A <= 1e-12:
        pi = math.exp(0.5 * (A + B))
        _deposit(f, grid, Htil * (1.0 - pi), 1.0)
        return f
    pd = build_product_dist(mixes, hp)
    if pd.av is None:
        f += density_from_cdf(pd.cdf, grid)
    else:
        d_at = Htil * (1.0 - np.exp(np.asarray(pd.av, dtype=float)))
        ap = np.asarray(pd.ap, dtype=float)
        f += density_from_cdf(lambda d: pd.cdf(d) - _atom_step_cdf(d_at, ap, d), grid)
        for d, p in zip(d_at, ap):
            _deposit(f, grid, float(d), float(p))
    return f


# ---------------------------------------------------------------------------
# 分布オブジェクト
# ---------------------------------------------------------------------------
@dataclass
class MixedDist:
    """混在モデルの累積ダメージ分布 (グリッド DP)。SumDist/ProductDist 互換 API。"""
    grid: np.ndarray
    dens: np.ndarray
    cum: np.ndarray               # 正規化済み累積 (cum[-1] == 1)
    support_lo: float
    support_hi: float
    mean: float                   # 厳密 (モーメント再帰)
    var: float                    # 厳密 (モーメント再帰)

    def cdf(self, xs) -> np.ndarray:
        xs = np.asarray(xs, dtype=float)
        F = np.interp(xs, self.grid, self.cum, left=0.0, right=1.0)
        F = np.where(xs < self.support_lo, 0.0, F)
        F = np.where(xs >= self.support_hi, 1.0, F)
        return np.clip(F, 0.0, 1.0)

    def pdf(self, xs) -> np.ndarray:
        xs = np.asarray(xs, dtype=float)
        f = np.interp(xs, self.grid, self.dens, left=0.0, right=0.0)
        f = np.where((xs < self.support_lo) | (xs > self.support_hi), 0.0, f)
        return np.clip(f, 0.0, None)


def _cumtrapz(f: np.ndarray, step: float) -> np.ndarray:
    out = np.zeros_like(f)
    out[1:] = np.cumsum(0.5 * (f[:-1] + f[1:]) * step)
    return out


def _density_moments(f: np.ndarray, grid: np.ndarray) -> tuple[float, float]:
    """格子密度の (平均, 分散) (台形則)。"""
    step = grid[1] - grid[0]
    tw = _trap_weights(grid.size, step)
    m0 = float(np.sum(f * tw))
    if not (m0 > 0):
        return 0.0, 0.0
    m1 = float(np.sum(grid * f * tw)) / m0
    m2 = float(np.sum(grid * grid * f * tw)) / m0
    return m1, max(m2 - m1 * m1, 0.0)


def _min_feature_width(specs, kinds, pre, hp: HPParams) -> float:
    """最も狭い連続成分のダメージ規模。y は従来どおり |H̃₁β|·幅 (開始時の倍率)、
    d は状態範囲の両端での減衰後の幅 (上限に張り付いて幅 0 の成分は点なので除く)。"""
    w_min = math.inf
    for (is_hp, mix), kind, (s_lo, s_hi) in zip(specs, kinds, pre):
        for u in mix:
            if not (u.hi > u.lo):
                continue
            if kind == "d":
                w = max(abs(_g(m * u.hi) - _g(m * u.lo))
                        for m in (hp_multiplier(s_lo, hp), hp_multiplier(s_hi, hp)))
            elif is_hp:
                w = (u.hi - u.lo) * abs(hp.Htil) * abs(hp.beta)
            else:
                w = u.hi - u.lo
            if w > 0:
                w_min = min(w_min, w)
    return w_min


def _propagate(blocks, hp: HPParams, grid: np.ndarray) -> np.ndarray:
    step = grid[1] - grid[0]
    f = first_block_density(blocks[0], hp, grid)
    for block in blocks[1:]:
        f = kernel_forward(f, grid, block_kernel(block, hp, step))
    return f


def build_mixed_dist(specs, hp: HPParams, n_grid: int | None = None,
                     kinds: list[str] | None = None) -> MixedDist:
    """混在モデルの累積ダメージ分布をブロック集約グリッド DP で構築する。

    d ヒット (倍率 → 減衰) を含む場合は閉形式のモーメントが無いので、台全体の
    粗いグリッドで 1 度伝播して平均・分散を得てから窓を決め、平均・分散も
    最終の密度から求める。含まない場合は従来どおり (モーメントは厳密)。"""
    if not specs:
        raise ValueError("ヒットがありません。")
    kinds_, pre, (sup_lo, sup_hi) = _state_pass(specs, hp)
    kinds = kinds or kinds_
    blocks = blocks_from_specs(specs, hp, kinds)
    decayed = "d" in kinds
    w_min = _min_feature_width(specs, kinds, pre, hp)
    # 下端はブロック伝播の中間状態 (累積ダメージ 0 から立ち上がる) を覆う必要が
    # あるため 0 (病的な負ダメージ設定では sup_lo)。上端のみ ±13σ 窓でクリップ。
    a = min(0.0, sup_lo)
    if decayed:
        b0 = sup_hi if sup_hi > a else a + max(1.0, abs(a) * 1e-9)
        n_c = _COARSE_N_MIN
        if math.isfinite(w_min) and w_min > 0:
            n_c = int(np.clip(math.ceil((b0 - a) / (w_min / 4.0)) + 1,
                              _COARSE_N_MIN, _COARSE_N_MAX))
        grid_c = np.linspace(a, b0, n_c)
        mean, var = _density_moments(_propagate(blocks, hp, grid_c), grid_c)
    else:
        mean, var = mixed_moments(specs, hp)
    std = math.sqrt(var)
    b = min(sup_hi, mean + _WINDOW_SIGMA * std) if std > 0 else sup_hi
    if b - a <= 0:
        b = a + max(1.0, abs(a) * 1e-9)

    if n_grid is None:
        # 最も狭い連続成分 (ダメージ規模) を ~16 点で解像する
        if math.isfinite(w_min) and w_min > 0:
            n_grid = int(np.clip(math.ceil((b - a) / (w_min / 16.0)) + 1,
                                 _GRID_N_MIN, _GRID_N_MAX))
        else:
            n_grid = _GRID_N_MIN
    grid = np.linspace(a, b, n_grid)
    step = grid[1] - grid[0]

    f = _propagate(blocks, hp, grid)

    cum = _cumtrapz(f, step)
    total = cum[-1]
    if total > 0:
        cum = cum / total
        f = f / total
    if decayed:
        mean, var = _density_moments(f, grid)
    return MixedDist(grid, f, cum, sup_lo, sup_hi, mean, var)


def normalize_specs(specs, hp: HPParams | None):
    """β=0 (R1=R0) の退化を処理する: HP依存ヒットは倍率一定 R0 の通常ダメージ
    g(R0·x) になるため、減衰前の混合を R0 倍して減衰に通し、通常ヒットに変換する。"""
    if hp is None or hp.beta != 0.0:
        return specs
    return [(False, decayed_scaled_mixture(m, hp.R0)) if is_hp else (is_hp, m)
            for is_hp, m in specs]


def build_dist_auto(specs, hp: HPParams | None):
    """混在状況に応じて SumDist / ProductDist / MixedDist を構築する。
    ProductDist は Htil の符号で CDF の向きを切り替えるため β<0 (R1<R0) もそのまま。
    全ヒット HP依存でも、倍率を掛けた後に減衰が掛かりうるなら積の構造が壊れる
    ので MixedDist (グリッド DP) へ回す。"""
    specs = normalize_specs(specs, hp)
    any_hp = any(is_hp for is_hp, _ in specs)
    all_hp = all(is_hp for is_hp, _ in specs) and bool(specs)
    if not any_hp or hp is None:
        return build_sum_dist([m for _f, m in specs])
    kinds = hit_kinds(specs, hp)
    if all_hp and "d" not in kinds:
        return build_product_dist([y_mixture(m, hp.beta) for _f, m in specs], hp)
    return build_mixed_dist(specs, hp, kinds=kinds)


# ---------------------------------------------------------------------------
# Monte Carlo (検証用)
# ---------------------------------------------------------------------------
def mc_mixed(specs, hp: HPParams, n: int, rng: np.random.Generator) -> np.ndarray:
    """混在モデルの累積ダメージ MC。漸化式を直接回す (正解基準)。
    HP依存ヒットは H ← H - g((βH + R0)·x) (倍率 → 減衰)、通常ヒットは H ← H - z。"""
    Hn = np.full(n, hp.H1, dtype=float)
    for is_hp, mix in specs:
        w = np.array([u.weight for u in mix])
        w = w / w.sum()
        comp = rng.choice(len(mix), size=n, p=w)
        x = np.empty(n)
        for j, u in enumerate(mix):
            m = comp == j
            cnt = int(m.sum())
            if cnt == 0:
                continue
            x[m] = rng.uniform(u.lo, u.hi, size=cnt) if u.hi > u.lo else u.lo
        if is_hp:
            Hn = Hn - decay_ext((hp.beta * Hn + hp.R0) * x)
        else:
            Hn = Hn - x
    return hp.H1 - Hn
