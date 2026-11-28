/**
 * COS 法 + 原子分離 (DP) によるダメージ分布エンジン (クライアントサイド)。
 *
 * app/backend/cos.py の忠実な移植であり、同 .py が正解基準
 * (tests/test_cos.py で検証済み)。理論は docs/saddlepoint.md・docs/discrete.md・
 * docs/product.md を参照。
 *
 * 3 モデル:
 *   - 和モデル (HP非依存): 合計 S_n = Σ X_i を COS 反転。
 *   - 積モデル (HP依存, ミカ型): D = H̃_1(1 - Π Y_n)、S = ln P = Σ ln Y_n を COS 反転。
 *   - 混在モデル (HP依存 + 通常、または倍率込みで減衰域に届く HP依存ヒットを含む):
 *     app/backend/mixed.py のグリッド DP。ゲームと同じく倍率を掛けた後の 1 Hit に
 *     減衰を掛ける (docs/mixed.md §7)。
 *
 * Dash は assets/ の .js をファイル名昇順で読むため、本ファイル (cos.js) は
 * simulation.js より先にロードされ、simulation.js から window.dash_clientside.cos.* を
 * 呼べる。減衰テーブル (SEGS) もここで一元管理し simulation.js から再利用する。
 */
(function () {
  "use strict";

  var ns = (window.dash_clientside = window.dash_clientside || {});
  ns.cos = {};

  // ===========================================================================
  // 減衰テーブル (app/backend/simulation.py の DAMAGE_FUNC が正本)
  // ===========================================================================
  var SEGS = [
    { xMin: 0, xMax: 4000000, a: 1.0, b: 0 },
    { xMin: 4000000, xMax: 6248000, a: 0.8, b: 4000000 - 0.8 * 4000000 },
    { xMin: 6248000, xMax: 8496000, a: 0.65, b: 5798400 - 0.65 * 6248000 },
    { xMin: 8496000, xMax: 10744000, a: 0.5, b: 7259600 - 0.5 * 8496000 },
    { xMin: 10744000, xMax: 12992000, a: 0.4, b: 8383600 - 0.4 * 10744000 },
    { xMin: 12992000, xMax: 15240000, a: 0.3, b: 9282800 - 0.3 * 12992000 },
    { xMin: 15240000, xMax: 17488000, a: 0.225, b: 9957200 - 0.225 * 15240000 },
    { xMin: 17488000, xMax: 19736000, a: 0.15, b: 10463000 - 0.15 * 17488000 },
    { xMin: 19736000, xMax: 22000000, a: 0.075, b: 10800200 - 0.075 * 19736000 },
    { xMin: 22000000, xMax: 1e20, a: 0.0, b: 10969999 },
  ];
  var INV = SEGS.map(function (s) {
    return { yLo: s.a * s.xMin + s.b, yHi: s.a * s.xMax + s.b, a: s.a, b: s.b };
  });

  function decay(x) {
    for (var i = 0; i < SEGS.length; i++) {
      if (x < SEGS[i].xMax) return SEGS[i].a * x + SEGS[i].b;
    }
    return SEGS[SEGS.length - 1].b;
  }
  function decayScalar(x) {
    // Python の _decay_scalar (x_lo <= x < x_hi)。上限超は cap。
    for (var i = 0; i < SEGS.length; i++) {
      if (x >= SEGS[i].xMin && x < SEGS[i].xMax) return SEGS[i].a * x + SEGS[i].b;
    }
    return SEGS[SEGS.length - 1].b;
  }
  function inverseDecay(y) {
    for (var i = 0; i < INV.length; i++) {
      var lo = Math.min(INV[i].yLo, INV[i].yHi);
      var hi = Math.max(INV[i].yLo, INV[i].yHi);
      if (y >= lo && y <= hi) {
        if (INV[i].a === 0) return SEGS[SEGS.length - 1].xMin;
        return (y - INV[i].b) / INV[i].a;
      }
    }
    return y;
  }
  // 減衰後ダメージの上限キャップ (DAMAGE_FUNC 末尾の定数項 = 10969999)。
  var DAMAGE_CAP = SEGS[SEGS.length - 1].b;

  // 安定値 x → 減衰前最小/減衰前最大 の比率 (1 − 1/(1+0.001x) + 0.2)。
  function stabilityMinRatio(x) {
    return 1.0 - 1.0 / (1.0 + 0.001 * x) + 0.2;
  }

  // ダメージ型 1 つの [減衰前下限, 減衰前上限]。最大がキャップに達し安定値が
  // 与えられている場合は、最小から 最大 = 最小 / stabilityMinRatio(x) で逆算する。
  function rawBounds(postMin, postMax, stability, damageMode) {
    if (damageMode !== "post_decay") return [postMin, Math.max(postMax, postMin)];
    var lo = inverseDecay(postMin), hi;
    if (stability != null && postMax >= DAMAGE_CAP) {
      var r = stabilityMinRatio(stability);
      hi = r > 0 ? lo / r : lo;
    } else {
      hi = inverseDecay(postMax);
    }
    return [lo, Math.max(hi, lo)];
  }

  ns.cos.SEGS = SEGS;
  ns.cos.decay = decay;
  ns.cos.inverseDecay = inverseDecay;
  ns.cos.DAMAGE_CAP = DAMAGE_CAP;
  ns.cos.stabilityMinRatio = stabilityMinRatio;
  ns.cos.rawBounds = rawBounds;

  // ===========================================================================
  // 設定
  // ===========================================================================
  var COS_L = 12.0;
  var COS_TERMS_PER_SIGMA = 256;
  var COS_N_MIN = 2048;
  var COS_N_MAX = 1 << 18;
  var ATOM_MERGE_TOL = 1e-6;
  var ATOM_MERGE_TOL_LN = 1e-9;
  var ATOM_MAX = 5000000;

  // ===========================================================================
  // カード → 1Hit 一様混合 (減衰の区分線形分割)
  //   成分は {weight, lo, hi}。退化 (lo==hi) は点質量。
  // ===========================================================================
  function splitUniformThroughDecay(a, b) {
    if (b <= a) {
      var y = decayScalar(a);
      return [{ w: 1.0, lo: y, hi: y }];
    }
    var parts = [];
    var total = b - a;
    for (var i = 0; i < SEGS.length; i++) {
      var lo = Math.max(a, SEGS[i].xMin);
      var hi = Math.min(b, SEGS[i].xMax);
      if (hi <= lo) continue;
      var w = (hi - lo) / total;
      var yLo = SEGS[i].a * lo + SEGS[i].b;
      var yHi = SEGS[i].a * hi + SEGS[i].b;
      if (yHi < yLo) { var t = yLo; yLo = yHi; yHi = t; }
      parts.push({ w: w, lo: yLo, hi: yHi });
    }
    if (!parts.length) return [{ w: 1.0, lo: a, hi: b }];
    return parts;
  }

  /** 1 枚のカード (params) → 1Hit の一様混合 [{weight, lo, hi}]。 */
  function cardToMixture(p, globalCrit, globalEvade, damageMode, globalStab) {
    var critMin = parseFloat(p.crit_min || 0);
    var critMax = parseFloat(p.crit_max || 0);
    var normalMin = parseFloat(p.normal_min || 0);
    var normalMax = parseFloat(p.normal_max || 0);
    var cr = (p.crit_rate != null ? parseFloat(p.crit_rate) : parseFloat(globalCrit || 0)) / 100;
    var er = (p.evade_rate != null ? parseFloat(p.evade_rate) : parseFloat(globalEvade || 0)) / 100;
    // 安定値は全体設定 (サイドバー) から取得する。
    var stab = globalStab != null && globalStab !== "" ? parseFloat(globalStab) : null;

    var cb = rawBounds(critMin, critMax, stab, damageMode);
    var nb = rawBounds(normalMin, normalMax, stab, damageMode);
    var critParts = splitUniformThroughDecay(cb[0], cb[1]);
    var normParts = splitUniformThroughDecay(nb[0], nb[1]);

    var mix = [];
    var i;
    if ((1 - er) * cr > 0) {
      for (i = 0; i < critParts.length; i++)
        mix.push({ weight: (1 - er) * cr * critParts[i].w, lo: critParts[i].lo, hi: critParts[i].hi });
    }
    if ((1 - er) * (1 - cr) > 0) {
      for (i = 0; i < normParts.length; i++)
        mix.push({ weight: (1 - er) * (1 - cr) * normParts[i].w, lo: normParts[i].lo, hi: normParts[i].hi });
    }
    if (er > 0) mix.push({ weight: er, lo: 0.0, hi: 0.0 });

    var totalW = 0;
    for (i = 0; i < mix.length; i++) totalW += mix[i].weight;
    if (totalW > 0) for (i = 0; i < mix.length; i++) mix[i].weight /= totalW;
    return mix;
  }

  /** HP依存カード用: 1Hit の **減衰前** の基礎ダメージ x の一様混合。
   *  ゲームでは HP 倍率を掛けた後の 1 Hit に減衰が掛かる (実ダメージ = g(倍率·x)) ので、
   *  ここでは減衰分割せず生ダメージのまま返す (cos.expand_card_to_raw_mixture の移植)。 */
  function cardToRawMixture(p, globalCrit, globalEvade, damageMode, globalStab) {
    var cr = (p.crit_rate != null ? parseFloat(p.crit_rate) : parseFloat(globalCrit || 0)) / 100;
    var er = (p.evade_rate != null ? parseFloat(p.evade_rate) : parseFloat(globalEvade || 0)) / 100;
    var stab = globalStab != null && globalStab !== "" ? parseFloat(globalStab) : null;
    var cb = rawBounds(parseFloat(p.crit_min || 0), parseFloat(p.crit_max || 0), stab, damageMode);
    var nb = rawBounds(parseFloat(p.normal_min || 0), parseFloat(p.normal_max || 0), stab, damageMode);
    var mix = [];
    if ((1 - er) * cr > 0) mix.push({ weight: (1 - er) * cr, lo: cb[0], hi: cb[1] });
    if ((1 - er) * (1 - cr) > 0) mix.push({ weight: (1 - er) * (1 - cr), lo: nb[0], hi: nb[1] });
    if (er > 0) mix.push({ weight: er, lo: 0.0, hi: 0.0 });
    var totalW = 0, i;
    for (i = 0; i < mix.length; i++) totalW += mix[i].weight;
    if (totalW > 0) for (i = 0; i < mix.length; i++) mix[i].weight /= totalW;
    return mix;
  }

  /** 減衰前の混合を k 倍してから減衰に通した混合 (β=0: HP依存 → 通常 g(R0·x))。 */
  function decayedScaledMixture(mix, k) {
    var out = [];
    for (var j = 0; j < mix.length; j++) {
      var lo = Math.min(mix[j].lo * k, mix[j].hi * k), hi = Math.max(mix[j].lo * k, mix[j].hi * k);
      if (!(hi > lo)) {
        var y = decay(lo);
        out.push({ weight: mix[j].weight, lo: y, hi: y });
      } else if (lo < 0) {
        out.push({ weight: mix[j].weight, lo: lo, hi: hi });
      } else {
        var parts = splitUniformThroughDecay(lo, hi);
        for (var i = 0; i < parts.length; i++)
          out.push({ weight: mix[j].weight * parts[i].w, lo: parts[i].lo, hi: parts[i].hi });
      }
    }
    return out;
  }

  /** カードの「HP依存」フラグを正規化する (Checklist の list / bool / 未指定=true)。 */
  function hpDepFlag(p) {
    var v = p ? p.hp_dep : null;
    if (v == null) return true;               // 後方互換: 未指定は HP依存
    if (Array.isArray(v)) return v.length > 0;
    return !!v;
  }

  /** 指定カード群を [{mix, rawMix, count, hpDep}] (カードごとに混合 + Hit数) に展開する。 */
  function buildGroups(indices, params, globalCrit, globalEvade, damageMode, globalStab) {
    var groups = [];
    for (var ii = 0; ii < indices.length; ii++) {
      var p = params[indices[ii]];
      if (!p) continue;
      var hits = parseInt(p.hits || 1);
      if (hits <= 0) continue;
      // 敵の数を Hit 数に掛けて総ヒット数とする (未入力/不正は 1)。
      var enemies = parseInt(p.enemies || 1);
      if (!(enemies >= 1)) enemies = 1;
      var dep = hpDepFlag(p);
      groups.push({
        idx: indices[ii],          // 元のカード index (蓄積スキルの対象指定で使う)
        mix: cardToMixture(p, globalCrit, globalEvade, damageMode, globalStab),
        // HP依存ヒットは減衰前の基礎ダメージで持つ (HP依存モード時のみ使う)
        rawMix: dep ? cardToRawMixture(p, globalCrit, globalEvade, damageMode, globalStab) : null,
        count: hits * enemies,
        hpDep: dep,
      });
    }
    return groups;
  }

  // ===========================================================================
  // 複素数配列ユーティリティ ({re: Float64Array, im: Float64Array})
  // ===========================================================================
  function cOnes(n) {
    var re = new Float64Array(n), im = new Float64Array(n);
    for (var k = 0; k < n; k++) re[k] = 1.0;
    return { re: re, im: im };
  }
  function cMulInto(a, b) { // a *= b (elementwise, in place)
    var re = a.re, im = a.im, bre = b.re, bim = b.im, n = re.length;
    for (var k = 0; k < n; k++) {
      var r = re[k] * bre[k] - im[k] * bim[k];
      var i = re[k] * bim[k] + im[k] * bre[k];
      re[k] = r; im[k] = i;
    }
  }
  function cPow(a, count) { // a^count (整数, exponentiation by squaring)
    var n = a.re.length;
    var r = cOnes(n);
    var b = { re: a.re.slice(), im: a.im.slice() };
    while (count > 0) {
      if (count & 1) cMulInto(r, b);
      count >>= 1;
      if (count > 0) cMulInto(b, b);
    }
    return r;
  }

  // ===========================================================================
  // 和モデル: 特性関数
  // ===========================================================================
  function mixtureCF(mix, u) {
    var n = u.length, re = new Float64Array(n), im = new Float64Array(n);
    for (var j = 0; j < mix.length; j++) {
      var w = mix[j].weight, c = 0.5 * (mix[j].lo + mix[j].hi), h = 0.5 * (mix[j].hi - mix[j].lo);
      for (var k = 0; k < n; k++) {
        var uk = u[k];
        var s;
        if (h === 0) s = 1.0;
        else { var uh = uk * h; s = uh === 0 ? 1.0 : Math.sin(uh) / uh; }
        var ang = uk * c;
        re[k] += w * s * Math.cos(ang);
        im[k] += w * s * Math.sin(ang);
      }
    }
    return { re: re, im: im };
  }
  function sumCF(groups, u) {
    var phi = cOnes(u.length);
    for (var g = 0; g < groups.length; g++) {
      cMulInto(phi, cPow(mixtureCF(groups[g].mix, u), groups[g].count));
    }
    return phi;
  }

  // ===========================================================================
  // 和モデル: 純原子部 (点質量成分の DP)
  // ===========================================================================
  function pointComps(mix) {
    var pts = [];
    for (var j = 0; j < mix.length; j++) if (mix[j].hi <= mix[j].lo) pts.push({ w: mix[j].weight, c: mix[j].lo });
    return pts.length ? pts : null;
  }
  function atomCF(groups, u) {
    var phi = cOnes(u.length), n = u.length;
    for (var g = 0; g < groups.length; g++) {
      var pts = pointComps(groups[g].mix);
      if (!pts) { return { re: new Float64Array(n), im: new Float64Array(n) }; }
      var gre = new Float64Array(n), gim = new Float64Array(n);
      for (var pi = 0; pi < pts.length; pi++) {
        for (var k = 0; k < n; k++) {
          var ang = u[k] * pts[pi].c;
          gre[k] += pts[pi].w * Math.cos(ang);
          gim[k] += pts[pi].w * Math.sin(ang);
        }
      }
      cMulInto(phi, cPow({ re: gre, im: gim }, groups[g].count));
    }
    return phi;
  }
  function mergeSorted(vals, probs, tol) {
    // vals は未ソート。ソートして tol 以内をマージ。
    var idx = vals.map(function (_, i) { return i; });
    idx.sort(function (i, j) { return vals[i] - vals[j]; });
    var ov = [], op = [];
    for (var t = 0; t < idx.length; t++) {
      var v = vals[idx[t]], p = probs[idx[t]];
      if (ov.length && v - ov[ov.length - 1] <= tol) op[op.length - 1] += p;
      else { ov.push(v); op.push(p); }
    }
    return { vals: ov, probs: op };
  }
  function atomPartDistribution(groups, tol) {
    var per = [];
    for (var g = 0; g < groups.length; g++) {
      var pts = pointComps(groups[g].mix);
      if (!pts) return null;
      per.push({ pts: pts, count: groups[g].count });
    }
    var vals = [0.0], probs = [1.0];
    for (var i = 0; i < per.length; i++) {
      for (var c = 0; c < per[i].count; c++) {
        var pts2 = per[i].pts;
        if (vals.length * pts2.length > ATOM_MAX) return null;
        var nv = [], np = [];
        for (var a = 0; a < vals.length; a++) {
          for (var b = 0; b < pts2.length; b++) {
            nv.push(vals[a] + pts2[b].c);
            np.push(probs[a] * pts2[b].w);
          }
        }
        var m = mergeSorted(nv, np, tol);
        vals = m.vals; probs = m.probs;
      }
    }
    return { vals: vals, probs: probs };
  }

  // 純原子部の昇順 (値, 累積確率) を作り、階段 CDF を引けるようにする。
  function atomCumulative(atom) {
    var idx = atom.vals.map(function (_, i) { return i; });
    idx.sort(function (i, j) { return atom.vals[i] - atom.vals[j]; });
    var av = [], cum = [0.0];
    for (var t = 0; t < idx.length; t++) {
      av.push(atom.vals[idx[t]]);
      cum.push(cum[cum.length - 1] + atom.probs[idx[t]]);
    }
    return { av: av, cum: cum };
  }
  function atomStepCDF(atomCum, x) {
    // Σ_{av <= x} p。searchsorted side="right"。
    var av = atomCum.av, lo = 0, hi = av.length;
    while (lo < hi) { var mid = (lo + hi) >> 1; if (av[mid] <= x) lo = mid + 1; else hi = mid; }
    return atomCum.cum[lo];
  }

  // ===========================================================================
  // 和モデル: モーメント・台・COS 区間
  // ===========================================================================
  function hitMoments(mix) {
    var w = 0, mu = 0, j;
    for (j = 0; j < mix.length; j++) mu += mix[j].weight * 0.5 * (mix[j].lo + mix[j].hi);
    var M2 = 0, M4 = 0;
    for (j = 0; j < mix.length; j++) {
      var c = 0.5 * (mix[j].lo + mix[j].hi), h = 0.5 * (mix[j].hi - mix[j].lo);
      var d = c - mu, h2 = h * h;
      M2 += mix[j].weight * (h2 / 3.0 + d * d);
      M4 += mix[j].weight * (h2 * h2 / 5.0 + 2.0 * d * d * h2 + d * d * d * d);
    }
    return { mu: mu, M2: M2, k4: M4 - 3.0 * M2 * M2 };
  }
  function supportBounds(groups) {
    var lo = 0, hi = 0;
    for (var g = 0; g < groups.length; g++) {
      var mlo = Infinity, mhi = -Infinity, mix = groups[g].mix;
      for (var j = 0; j < mix.length; j++) { if (mix[j].lo < mlo) mlo = mix[j].lo; if (mix[j].hi > mhi) mhi = mix[j].hi; }
      lo += groups[g].count * mlo; hi += groups[g].count * mhi;
    }
    return { lo: lo, hi: hi };
  }

  // ===========================================================================
  // COS 級数評価 (Chebyshev/三角漸化式で trig 呼び出しを削減)
  // ===========================================================================
  function cosSeries(FkHalf, a, du, x) {
    // Σ_k FkHalf[k] cos(k·θ),  θ = du·(x−a),  FkHalf[0] は半分済み
    var theta = du * (x - a);
    var ct = Math.cos(theta);
    var sum = FkHalf[0];
    if (FkHalf.length > 1) sum += FkHalf[1] * ct;
    var cm1 = 1.0, ck = ct;
    for (var k = 2; k < FkHalf.length; k++) {
      var cn = 2 * ct * ck - cm1;
      cm1 = ck; ck = cn;
      sum += FkHalf[k] * cn;
    }
    return sum;
  }
  function sinSeriesOverU(Fk, a, du, x) {
    // 0.5·Fk[0]·(x−a) + Σ_{k≥1} Fk[k] sin(k·θ)/(k·du)
    var theta = du * (x - a);
    var st = Math.sin(theta), ct = Math.cos(theta);
    var sum = 0.5 * Fk[0] * (x - a);
    var sm1 = 0.0, sk = st;
    if (Fk.length > 1) sum += Fk[1] * sk / du;
    for (var k = 2; k < Fk.length; k++) {
      var sn = 2 * ct * sk - sm1;
      sm1 = sk; sk = sn;
      sum += Fk[k] * sn / (k * du);
    }
    return sum;
  }

  // ===========================================================================
  // 和モデル: 分布の構築
  // ===========================================================================
  function makeFk(phi, u, a, L) {
    var n = u.length, Fk = new Float64Array(n), two = 2.0 / L;
    for (var k = 0; k < n; k++) {
      var ua = u[k] * a;
      Fk[k] = two * (phi.re[k] * Math.cos(ua) + phi.im[k] * Math.sin(ua));
    }
    return Fk;
  }

  function buildSumDist(groups, dp) {
    if (dp === undefined) dp = true;
    // COS 区間
    var mean = 0, varSum = 0, k4 = 0, g;
    for (g = 0; g < groups.length; g++) {
      var hm = hitMoments(groups[g].mix);
      mean += groups[g].count * hm.mu;
      varSum += groups[g].count * hm.M2;
      k4 += groups[g].count * hm.k4;
    }
    var std = varSum > 0 ? Math.sqrt(varSum) : 0;
    var sb = supportBounds(groups);
    var a, b, widthSigma;
    if (std > 0) {
      var half = COS_L * Math.sqrt(varSum + Math.sqrt(Math.abs(k4)));
      a = Math.max(sb.lo, mean - half);
      b = Math.min(sb.hi, mean + half);
      widthSigma = (b - a) / std;
    } else { a = sb.lo; b = sb.hi; widthSigma = 1.0; }
    var nTerms = Math.ceil(COS_TERMS_PER_SIGMA * widthSigma);
    nTerms = Math.max(COS_N_MIN, Math.min(COS_N_MAX, nTerms));

    var L = b - a, du = Math.PI / L;
    var u = new Float64Array(nTerms);
    for (var k = 0; k < nTerms; k++) u[k] = k * du;

    var phi = sumCF(groups, u);
    var atomCum = null;
    if (dp) {
      var atom = atomPartDistribution(groups, ATOM_MERGE_TOL);
      if (atom && atom.vals.length) {
        var aphi = atomCF(groups, u);
        for (var kk = 0; kk < nTerms; kk++) { phi.re[kk] -= aphi.re[kk]; phi.im[kk] -= aphi.im[kk]; }
        atomCum = atomCumulative(atom);
      }
    }
    var Fk = makeFk(phi, u, a, L);
    var FkHalf = Fk.slice(); FkHalf[0] *= 0.5;

    return {
      kind: "sum", a: a, b: b, du: du, Fk: Fk, FkHalf: FkHalf,
      atomCum: atomCum, supportLo: sb.lo, supportHi: sb.hi,
      mean: mean, std: std,
      cdf: function (x) {
        if (x < this.supportLo) return 0.0;
        if (x >= this.supportHi) return 1.0;
        var v = sinSeriesOverU(this.Fk, this.a, this.du, x);
        if (this.atomCum) v += atomStepCDF(this.atomCum, x);
        return Math.min(1.0, Math.max(0.0, v));
      },
      pdf: function (x) {
        if (x < this.supportLo || x > this.supportHi) return 0.0;
        return Math.max(0.0, cosSeries(this.FkHalf, this.a, this.du, x));
      },
    };
  }

  // ===========================================================================
  // 積モデル (HP依存): Y = 1 - β x、ln Y の特性関数
  // ===========================================================================
  function yMixture(mix, beta) {
    var out = [];
    for (var j = 0; j < mix.length; j++) {
      var y1 = 1.0 - beta * mix[j].lo, y2 = 1.0 - beta * mix[j].hi;
      var lo = Math.min(y1, y2), hi = Math.max(y1, y2);
      if (!(lo > 0.0)) throw new Error("β x ≥ 1 となり Y≤0。HPが負になる設定。");
      out.push({ weight: mix[j].weight, lo: lo, hi: hi });
    }
    return out;
  }
  function logmixCF(ymix, u) {
    var n = u.length, re = new Float64Array(n), im = new Float64Array(n);
    for (var j = 0; j < ymix.length; j++) {
      var w = ymix[j].weight, p = ymix[j].lo, q = ymix[j].hi;
      if (q <= p) {
        var lp0 = Math.log(p);
        for (var k = 0; k < n; k++) { var ang = u[k] * lp0; re[k] += w * Math.cos(ang); im[k] += w * Math.sin(ang); }
      } else {
        var lp = Math.log(p), lq = Math.log(q), dpq = q - p;
        for (var k2 = 0; k2 < n; k2++) {
          var uk = u[k2];
          // num = q e^{i u lq} - p e^{i u lp}
          var nre = q * Math.cos(uk * lq) - p * Math.cos(uk * lp);
          var nim = q * Math.sin(uk * lq) - p * Math.sin(uk * lp);
          // denom = (q-p)(1 + i u)
          var dre = dpq, dim = dpq * uk;
          var den = dre * dre + dim * dim;
          re[k2] += w * (nre * dre + nim * dim) / den;
          im[k2] += w * (nim * dre - nre * dim) / den;
        }
      }
    }
    return { re: re, im: im };
  }
  function cfSHits(ygroups, u) {
    var phi = cOnes(u.length);
    for (var g = 0; g < ygroups.length; g++) cMulInto(phi, cPow(logmixCF(ygroups[g].ymix, u), ygroups[g].count));
    return phi;
  }
  function supportBoundsHits(ygroups) {
    var lo = 0, hi = 0;
    for (var g = 0; g < ygroups.length; g++) {
      var mlo = Infinity, mhi = -Infinity, ym = ygroups[g].ymix;
      for (var j = 0; j < ym.length; j++) { var ll = Math.log(ym[j].lo), hh = Math.log(ym[j].hi); if (ll < mlo) mlo = ll; if (hh > mhi) mhi = hh; }
      lo += ygroups[g].count * mlo; hi += ygroups[g].count * mhi;
    }
    return { lo: lo, hi: hi };
  }
  function logmixMoments(ymix) {
    var mean = 0, ex2 = 0;
    for (var j = 0; j < ymix.length; j++) {
      var w = ymix[j].weight, p = ymix[j].lo, q = ymix[j].hi, m1, e2;
      if (q <= p) { m1 = Math.log(p); e2 = m1 * m1; }
      else {
        var lp = Math.log(p), lq = Math.log(q);
        m1 = (q * lq - p * lp) / (q - p) - 1.0;
        var aq = q * (lq * lq - 2.0 * lq + 2.0), ap = p * (lp * lp - 2.0 * lp + 2.0);
        e2 = (aq - ap) / (q - p);
      }
      mean += w * m1; ex2 += w * e2;
    }
    return { mean: mean, var: ex2 - mean * mean };
  }
  function yRawMoment(ymix, kk) {
    var m = 0;
    for (var j = 0; j < ymix.length; j++) {
      var w = ymix[j].weight, p = ymix[j].lo, q = ymix[j].hi;
      if (q <= p) m += w * Math.pow(p, kk);
      else m += w * (Math.pow(q, kk + 1) - Math.pow(p, kk + 1)) / ((kk + 1) * (q - p));
    }
    return m;
  }
  function damageMomentsHits(ygroups, Htil) {
    var EP = 1, EP2 = 1;
    for (var g = 0; g < ygroups.length; g++) {
      EP *= Math.pow(yRawMoment(ygroups[g].ymix, 1), ygroups[g].count);
      EP2 *= Math.pow(yRawMoment(ygroups[g].ymix, 2), ygroups[g].count);
    }
    return { mean: Htil * (1.0 - EP), var: Htil * Htil * (EP2 - EP * EP) };
  }
  // 積モデルの純原子部 (ln スケール)
  function pointCompsLn(ymix) {
    var pts = [];
    for (var j = 0; j < ymix.length; j++) if (ymix[j].hi <= ymix[j].lo) pts.push({ w: ymix[j].weight, c: Math.log(ymix[j].lo) });
    return pts.length ? pts : null;
  }
  function atomCFHitsLn(ygroups, u) {
    var n = u.length, phi = cOnes(n);
    for (var g = 0; g < ygroups.length; g++) {
      var pts = pointCompsLn(ygroups[g].ymix);
      if (!pts) return { re: new Float64Array(n), im: new Float64Array(n) };
      var gre = new Float64Array(n), gim = new Float64Array(n);
      for (var pi = 0; pi < pts.length; pi++)
        for (var k = 0; k < n; k++) { var ang = u[k] * pts[pi].c; gre[k] += pts[pi].w * Math.cos(ang); gim[k] += pts[pi].w * Math.sin(ang); }
      cMulInto(phi, cPow({ re: gre, im: gim }, ygroups[g].count));
    }
    return phi;
  }
  function atomPartDistributionLn(ygroups) {
    var per = [];
    for (var g = 0; g < ygroups.length; g++) {
      var pts = pointCompsLn(ygroups[g].ymix);
      if (!pts) return null;
      per.push({ pts: pts, count: ygroups[g].count });
    }
    var vals = [0.0], probs = [1.0];
    for (var i = 0; i < per.length; i++) {
      for (var c = 0; c < per[i].count; c++) {
        var pts2 = per[i].pts;
        if (vals.length * pts2.length > ATOM_MAX) return null;
        var nv = [], np = [];
        for (var a = 0; a < vals.length; a++)
          for (var b = 0; b < pts2.length; b++) { nv.push(vals[a] + pts2[b].c); np.push(probs[a] * pts2[b].w); }
        var m = mergeSorted(nv, np, ATOM_MERGE_TOL_LN);
        vals = m.vals; probs = m.probs;
      }
    }
    return { vals: vals, probs: probs };
  }

  function buildProductDist(ygroups, hp, dp) {
    if (dp === undefined) dp = true;
    var sb = supportBoundsHits(ygroups);
    var a = sb.lo, b = sb.hi;
    var meanS = 0, varS = 0, g;
    for (g = 0; g < ygroups.length; g++) {
      var lm = logmixMoments(ygroups[g].ymix);
      meanS += ygroups[g].count * lm.mean; varS += ygroups[g].count * lm.var;
    }
    var stdS = varS > 0 ? Math.sqrt(varS) : (b - a);
    var widthSigma = stdS > 0 ? (b - a) / stdS : 1.0;
    var nTerms = Math.max(1024, Math.min(COS_N_MAX, Math.ceil(COS_TERMS_PER_SIGMA * widthSigma)));

    var L = b - a, du = Math.PI / L;
    var u = new Float64Array(nTerms);
    for (var k = 0; k < nTerms; k++) u[k] = k * du;

    var phi = cfSHits(ygroups, u);
    var atomCum = null;
    if (dp) {
      var atom = atomPartDistributionLn(ygroups);
      if (atom && atom.vals.length) {
        var aphi = atomCFHitsLn(ygroups, u);
        for (var kk = 0; kk < nTerms; kk++) { phi.re[kk] -= aphi.re[kk]; phi.im[kk] -= aphi.im[kk]; }
        atomCum = atomCumulative(atom);
      }
    }
    var Fk = makeFk(phi, u, a, L);
    var FkHalf = Fk.slice(); FkHalf[0] *= 0.5;
    var Htil = hp.Htil;
    // 高ダメージ端: H̃>0 (β>0) は S=a (最小)、H̃<0 (β<0) は S=b (最大) で実現。
    var dMax = -Htil * Math.expm1(Htil < 0 ? b : a);
    var dm = damageMomentsHits(ygroups, Htil);

    return {
      kind: "product", a: a, b: b, du: du, Fk: Fk, FkHalf: FkHalf,
      atomCum: atomCum, Htil: Htil, dMax: dMax,
      supportLo: 0.0, supportHi: dMax,
      mean: dm.mean, std: Math.sqrt(Math.max(dm.var, 0)),
      _cdfS: function (s) {
        var v = sinSeriesOverU(this.Fk, this.a, this.du, s);
        if (this.atomCum) v += atomStepCDF(this.atomCum, s);
        return Math.min(1.0, Math.max(0.0, v));
      },
      cdf: function (d) {
        if (d < 0) return 0.0;
        var arg = 1.0 - d / this.Htil;
        if (!(arg > 0.0)) return 1.0;           // β>0: d >= Htil (台の右外)
        var s = Math.log1p(-d / this.Htil);
        // D は H̃>0 (β>0) で S の減少関数、H̃<0 (β<0) で増加関数。向きで反転。
        var inc = this.Htil < 0;
        if (s < this.a) return inc ? 0.0 : 1.0;
        if (s > this.b) return inc ? 1.0 : 0.0;
        var Fs = this._cdfS(s);
        return Math.min(1.0, Math.max(0.0, inc ? Fs : 1.0 - Fs));
      },
      pdf: function (d) {
        if (d < 0) return 0.0;
        var arg = 1.0 - d / this.Htil;
        if (!(arg > 0.0)) return 0.0;
        var s = Math.log1p(-d / this.Htil);
        if (s < this.a || s > this.b) return 0.0;
        return Math.max(0.0, cosSeries(this.FkHalf, this.a, this.du, s) / Math.abs(this.Htil - d));
      },
    };
  }

  // ===========================================================================
  // 混在モデル (HP依存 + 通常ダメージ): ブロック集約グリッド DP
  //   app/backend/mixed.py の移植。理論は docs/mixed.md。
  //   状態 s = 累積ダメージの 1 次元 Markov。同型連続ブロックごとに厳密 CDF
  //   (和モデル COS / 積モデル COS) をセル離散化したアフィンカーネル
  //   {(a_i, c_i, w_i): s' = a_i s + c_i} を密度へ適用する。
  //   倍率 → 減衰 (docs/mixed.md §7): HP依存ヒットは減衰前の基礎ダメージ x で持ち、
  //   倍率·x が減衰の屈曲点 (4,000,000) を超えうるヒットは d ブロックとして
  //   1 発ずつ、状態ごとの増分 (一様箱の混合) を三角基底へ射影して伝播する。
  // ===========================================================================
  var MIXED_NODES_MIN = 33, MIXED_NODES_MAX = 512;
  var MIXED_GRID_MIN = 2001, MIXED_GRID_MAX = 16001;
  var MIXED_COARSE_MIN = 1001, MIXED_COARSE_MAX = 4001;
  var MIXED_WINDOW_SIGMA = 13.0;
  var DECAY_KNEE = SEGS[0].xMax;
  var POINT_TOL = 1e-9;

  function mixBounds(mix) {
    var lo = Infinity, hi = -Infinity;
    for (var j = 0; j < mix.length; j++) {
      if (mix[j].lo < lo) lo = mix[j].lo;
      if (mix[j].hi > hi) hi = mix[j].hi;
    }
    return { lo: lo, hi: hi };
  }
  /** 累積ダメージ s (= H₁ - 現在HP) での倍率 β(H₁ - s) + R0。 */
  function hpMult(s, hpP) { return hpP.beta * (hpP.H1 - s) + hpP.R0; }
  /** HP依存ヒット 1 発の状態写像 s + g(倍率(s)·x) (decay は負を恒等で通す)。 */
  function hpStep(x, s, hpP) { return s + decay(hpMult(s, hpP) * x); }

  /** グループ列 → ヒット列 [{hp, mix, g}] (HP依存は減衰前の rawMix)。 */
  function hitSeq(groups) {
    var hits = [];
    for (var g = 0; g < groups.length; g++) {
      var hp = groups[g].hpDep;
      var mix = hp ? groups[g].rawMix : groups[g].mix;
      for (var t = 0; t < groups[g].count; t++) hits.push({ hp: hp, mix: mix, g: g });
    }
    return hits;
  }

  /** 状態範囲の区間演算と各ヒットの種別 ("z" / "y" / "d")。mixed._state_pass の移植。 */
  function statePass(hits, hpP) {
    var lo = 0, hi = 0, kinds = [], pre = [];
    for (var i = 0; i < hits.length; i++) {
      pre.push([lo, hi]);
      var b = mixBounds(hits[i].mix);
      if (!hits[i].hp) { kinds.push("z"); lo += b.lo; hi += b.hi; continue; }
      var m1 = hpMult(lo, hpP), m2 = hpMult(hi, hpP);
      var uMax = Math.max(m1 * b.lo, m1 * b.hi, m2 * b.lo, m2 * b.hi);
      kinds.push(uMax > DECAY_KNEE ? "d" : "y");
      var c = [hpStep(b.lo, lo, hpP), hpStep(b.lo, hi, hpP),
               hpStep(b.hi, lo, hpP), hpStep(b.hi, hi, hpP)];
      lo = Math.min.apply(null, c);
      hi = Math.max.apply(null, c);
    }
    return { kinds: kinds, pre: pre, lo: lo, hi: hi };
  }

  /** ヒット列を同型連続ブロックへ。z: {mix,count}、y: {ymix,count}、d: 1 発ずつ。 */
  function mixedBlocks(hits, kinds, beta) {
    var blocks = [];
    for (var i = 0; i < hits.length; i++) {
      var kind = kinds[i], last = blocks.length ? blocks[blocks.length - 1] : null;
      if (kind === "d") { blocks.push({ kind: "d", mix: hits[i].mix }); continue; }
      if (last && last.kind === kind) {
        var it = last.items[last.items.length - 1];
        if (it.src === hits[i].mix) { it.count += 1; continue; }
      } else {
        last = { kind: kind, items: [] };
        blocks.push(last);
      }
      last.items.push(kind === "y"
        ? { ymix: yMixture(hits[i].mix, beta), count: 1, src: hits[i].mix }
        : { mix: hits[i].mix, count: 1, src: hits[i].mix });
    }
    return blocks;
  }

  /** 累積ダメージ D の厳密な (平均, 分散)。H̃ のモーメント再帰 (d ヒットが無い場合のみ)。 */
  function mixedMoments(hits, hpP) {
    var m1 = hpP.Htil, m2 = hpP.Htil * hpP.Htil;
    for (var i = 0; i < hits.length; i++) {
      var mix = hits[i].mix, j, c;
      if (hits[i].hp) {
        var ym = yMixture(mix, hpP.beta);
        m1 *= yRawMoment(ym, 1);
        m2 *= yRawMoment(ym, 2);
      } else {
        var z1 = 0, z2 = 0;
        for (j = 0; j < mix.length; j++) {
          c = mix[j];
          var mid = 0.5 * (c.lo + c.hi), h = 0.5 * (c.hi - c.lo);
          z1 += c.weight * mid;
          z2 += c.weight * (mid * mid + h * h / 3.0);
        }
        m2 = m2 - 2.0 * z1 * m1 + z2;
        m1 = m1 - z1;
      }
    }
    return { mean: hpP.Htil - m1, var: Math.max(m2 - m1 * m1, 0) };
  }

  /** セル境界の連続部 CDF から (セル中点, 両端, 質量) ノード列 (質量 0 のセルは除去)。
   *  total は連続部の全質量 (原子分離後は 1 - 原子質量)。atoms があれば幅 0 の
   *  点ノードとして厳密位置で足してから正規化する (位置量子化を避ける。mixed.py と同じ)。 */
  function cdfNodes(F, edges, total, atoms) {
    if (total === undefined) total = 1.0;
    var n = F.length, i;
    var G = new Float64Array(n);
    var run = 0;
    for (i = 0; i < n; i++) {
      run = Math.max(run, Math.min(total, Math.max(0, F[i])));
      G[i] = run;
    }
    G[0] = 0.0; G[n - 1] = total;
    var mids = [], lo = [], hi = [], w = [], total = 0;
    for (i = 0; i + 1 < n; i++) {
      var wi = G[i + 1] - G[i];
      if (wi > 1e-14) {
        mids.push(0.5 * (edges[i] + edges[i + 1]));
        lo.push(edges[i]); hi.push(edges[i + 1]);
        w.push(wi);
        total += wi;
      }
    }
    if (atoms) {
      for (i = 0; i < atoms.av.length; i++) {
        var pm = atoms.cum[i + 1] - atoms.cum[i];
        if (!(pm > 0)) continue;
        mids.push(atoms.av[i]); lo.push(atoms.av[i]); hi.push(atoms.av[i]);
        w.push(pm);
        total += pm;
      }
    }
    if (!mids.length) {
      var e = edges[n >> 1];
      return { mids: [e], lo: [e], hi: [e], w: [1.0] };
    }
    var sum = 0;
    for (i = 0; i < w.length; i++) sum += w[i];
    for (i = 0; i < w.length; i++) w[i] /= sum;
    return { mids: mids, lo: lo, hi: hi, w: w };
  }
  function atomMass(atomCum) { return atomCum ? atomCum.cum[atomCum.cum.length - 1] : 0; }

  function mixedNNodes(width, step) {
    if (!(width > 0) || !(step > 0)) return MIXED_NODES_MIN;
    return Math.max(MIXED_NODES_MIN,
                    Math.min(MIXED_NODES_MAX, Math.ceil(width / (2 * step))));
  }

  function zBlockBounds(items) {
    var lo = 0, hi = 0;
    for (var i = 0; i < items.length; i++) {
      var b = mixBounds(items[i].mix);
      lo += items[i].count * b.lo;
      hi += items[i].count * b.hi;
    }
    return { lo: lo, hi: hi };
  }

  function pointKernel(a, c) {
    return { a: [a], c: [c], w: [1.0], a1: [a], c1: [c], a2: [a], c2: [c] };
  }

  /** ブロックのカーネル。z/y はアフィン {a, c, w} + セル両端の写像 {a1,c1,a2,c2}
   *  (純原子部は厳密位置の点ノード)。d は状態依存の非線形写像なので {kind:"d", mix}。 */
  function blockKernel(block, hpP, step) {
    var n, edges, F, i, nodes;
    if (block.kind === "d") return { kind: "d", mix: block.mix };
    if (block.kind === "z") {
      var zb = zBlockBounds(block.items);
      if (zb.hi - zb.lo <= 1e-9) return pointKernel(1.0, 0.5 * (zb.lo + zb.hi));
      var dist = buildSumDist(block.items, true);
      n = mixedNNodes(zb.hi - zb.lo, step);
      edges = new Float64Array(n + 1);
      F = new Float64Array(n + 1);
      var zac = dist.atomCum;
      for (i = 0; i <= n; i++) {
        edges[i] = zb.lo + (zb.hi - zb.lo) * i / n;
        F[i] = dist.cdf(edges[i]) - (zac ? atomStepCDF(zac, edges[i]) : 0);
      }
      nodes = cdfNodes(F, edges, 1.0 - atomMass(zac), zac);
      var ones = nodes.mids.map(function () { return 1.0; });
      return { a: ones, c: nodes.mids, w: nodes.w, a1: ones, c1: nodes.lo, a2: ones, c2: nodes.hi };
    }
    // y ブロック: ブロック積 π = ΠY。ln π の厳密 CDF をセル離散化。
    var sb = supportBoundsHits(block.items);
    var A = sb.lo, B = sb.hi;
    var dmgScale = Math.abs(hpP.Htil) * Math.abs(Math.exp(B) - Math.exp(A));
    if (dmgScale <= 1e-9 || B - A <= 1e-12) {
      var pi0 = Math.exp(0.5 * (A + B));
      return pointKernel(pi0, hpP.Htil * (1.0 - pi0));
    }
    var pd = buildProductDist(block.items, hpP, true);
    n = mixedNNodes(dmgScale, step);
    edges = new Float64Array(n + 1);
    F = new Float64Array(n + 1);
    var yac = pd.atomCum;
    for (i = 0; i <= n; i++) {
      edges[i] = A + (B - A) * i / n;
      F[i] = pd._cdfS(edges[i]) - (yac ? atomStepCDF(yac, edges[i]) : 0);
    }
    nodes = cdfNodes(F, edges, 1.0 - atomMass(yac), yac);
    var k = { a: [], c: [], w: nodes.w, a1: [], c1: [], a2: [], c2: [] };
    for (i = 0; i < nodes.mids.length; i++) {
      var pi = Math.exp(nodes.mids[i]), p1 = Math.exp(nodes.lo[i]), p2 = Math.exp(nodes.hi[i]);
      k.a.push(pi); k.c.push(hpP.Htil * (1.0 - pi));
      k.a1.push(p1); k.c1.push(hpP.Htil * (1.0 - p1));
      k.a2.push(p2); k.c2.push(hpP.Htil * (1.0 - p2));
    }
    return k;
  }

  // ---- 三角 (hat) 基底への射影 (mixed.deposit_boxes の移植) ----
  // node はノード質量、diff は「その番号以降の全ノードに足す」差分配列 (長さ n+1)。
  function hatPoint(node, n, g0, step, pos, mass) {
    var x = (pos - g0) / step;
    if (x < 0) x = 0;
    if (x > n - 1) x = n - 1;
    var i = Math.min(Math.floor(x), n - 2), t = x - i;
    node[i] += mass * (1 - t);
    node[i + 1] += mass * t;
  }
  function hatEdge(node, diff, n, g0, step, e, v) {
    var x = (e - g0) / step, j0 = Math.floor(x), th = x - j0;
    if (j0 >= 0 && j0 < n) node[j0] += v * 0.5 * (1 - th) * (1 - th);
    if (j0 + 1 >= 0 && j0 + 1 < n) node[j0 + 1] += v * (1 - 0.5 * th * th);
    var st = j0 + 2;
    if (st < 0) st = 0;
    if (st < n) diff[st] += v;
  }
  function hatBox(node, diff, n, g0, step, lo, hi, mass) {
    if (mass === 0) return;
    if (hi - lo <= POINT_TOL * step) { hatPoint(node, n, g0, step, 0.5 * (lo + hi), mass); return; }
    var v = mass / (hi - lo) * step;
    hatEdge(node, diff, n, g0, step, lo, v);
    hatEdge(node, diff, n, g0, step, hi, -v);
  }
  function trapW(j, n, step) { return (j === 0 || j === n - 1) ? 0.5 * step : step; }
  /** ノード質量 + 差分配列 → 密度。 */
  function hatToDensity(node, diff, n, step) {
    var f = new Float64Array(n), run = 0;
    for (var j = 0; j < n; j++) {
      run += diff[j];
      f[j] = (node[j] + run) / trapW(j, n, step);
    }
    return f;
  }

  /** 状態 s (質量 m) から d ヒット 1 発: 増分 = 「成分 × 減衰区間」の一様箱の混合。 */
  function pushDecayHit(node, diff, n, g0, step, s, m, mix, hpP) {
    var M = hpMult(s, hpP), last = SEGS.length - 1;
    for (var c = 0; c < mix.length; c++) {
      var u = mix[c], a = M * u.lo, b = M * u.hi;
      var lo = Math.min(a, b), hi = Math.max(a, b), wm = m * u.weight;
      if (!(hi > lo)) { hatPoint(node, n, g0, step, s + decay(lo), wm); continue; }
      var width = hi - lo;
      for (var k = 0; k <= last; k++) {
        var eLo = k === 0 ? -Infinity : SEGS[k].xMin;
        var eHi = k === last ? Infinity : SEGS[k].xMax;
        var p = Math.max(lo, eLo), q = Math.min(hi, eHi);
        if (!(q > p)) continue;
        hatBox(node, diff, n, g0, step, s + SEGS[k].a * p + SEGS[k].b,
               s + SEGS[k].a * q + SEGS[k].b, wm * (q - p) / width);
      }
    }
  }
  function decayForward(f, grid, mix, hpP) {
    var n = grid.length, step = grid[1] - grid[0], g0 = grid[0];
    var node = new Float64Array(n), diff = new Float64Array(n + 1);
    for (var j = 0; j < n; j++) {
      var m = f[j] * trapW(j, n, step);
      if (m !== 0) pushDecayHit(node, diff, n, g0, step, grid[j], m, mix, hpP);
    }
    return hatToDensity(node, diff, n, step);
  }

  /** 前向き密度伝播。アフィンは f'(t) = Σ_i (w_i/a_i) f((t - c_i)/a_i) の補間で引くが、
   *  左端ノードの半セル質量 (状態 0 の点質量) だけはセルの一様箱として押し出す
   *  (補間で引くと端の外が 0 扱いになり、シフトの端数次第で質量が化けるため)。 */
  function kernelForward(f, grid, kern, hpP) {
    if (kern.kind === "d") return decayForward(f, grid, kern.mix, hpP);
    var n = grid.length, out = new Float64Array(n);
    var g0 = grid[0], step = grid[1] - grid[0];
    var m0 = 0.5 * step * f[0];
    for (var i = 0; i < kern.a.length; i++) {
      var ai = kern.a[i], ci = kern.c[i], wi = kern.w[i] / ai;
      for (var k = 0; k < n; k++) {
        var t = ((grid[k] - ci) / ai - g0) / step;
        if (t < 0 || t > n - 1) continue;
        var i0 = Math.min(Math.floor(t), n - 2);
        var fr = t - i0;
        var f0 = i0 === 0 ? 0.0 : f[i0];
        out[k] += wi * (f0 * (1 - fr) + f[i0 + 1] * fr);
      }
    }
    if (m0 !== 0) {
      var node = new Float64Array(n), diff = new Float64Array(n + 1);
      for (var q = 0; q < kern.w.length; q++) {
        var e1 = kern.a1[q] * g0 + kern.c1[q], e2 = kern.a2[q] * g0 + kern.c2[q];
        hatBox(node, diff, n, g0, step, Math.min(e1, e2), Math.max(e1, e2), kern.w[q] * m0);
      }
      var add = hatToDensity(node, diff, n, step);
      for (var r = 0; r < n; r++) out[r] += add[r];
    }
    return out;
  }

  /** 点質量を隣接 2 格子点へ線形分配 (台形積分で質量保存)。 */
  function depositMass(f, grid, pos, mass) {
    var n = grid.length, step = grid[1] - grid[0];
    if (pos <= grid[0]) { f[0] += mass / (0.5 * step); return; }
    if (pos >= grid[n - 1]) { f[n - 1] += mass / (0.5 * step); return; }
    var x = (pos - grid[0]) / step;
    var i = Math.min(Math.floor(x), n - 2);
    var t = x - i;
    var shares = [[i, mass * (1 - t)], [i + 1, mass * t]];
    for (var s = 0; s < 2; s++) {
      var j = shares[s][0];
      var weight = (j === 0 || j === n - 1) ? 0.5 * step : step;
      f[j] += shares[s][1] / weight;
    }
  }

  /** 連続部 CDF をグリッドの双対セル [t_j ± Δ/2] の質量へ射影した密度
   *  (mixed.density_from_cdf の移植。pdf の標本化は不連続な箱で Gibbs を拾うため)。 */
  function densityFromCdf(cdfCont, grid) {
    var n = grid.length, step = grid[1] - grid[0], f = new Float64Array(n);
    var prev = 0.0;
    for (var j = 0; j < n; j++) {
      var Fe = j < n - 1 ? cdfCont(grid[j] + 0.5 * step) : cdfCont(grid[n - 1]);
      if (Fe < prev) Fe = prev;
      f[j] = (Fe - prev) / trapW(j, n, step);
      prev = Fe;
    }
    return f;
  }

  /** 状態 0 から最初のブロックを適用した密度 (厳密 CDF のセル射影 + 原子デポジット)。 */
  function firstBlockDensity(block, hpP, grid) {
    var f, k, i, n = grid.length, step = grid[1] - grid[0];
    if (block.kind === "d") {
      var node = new Float64Array(n), diff = new Float64Array(n + 1);
      pushDecayHit(node, diff, n, grid[0], step, 0.0, 1.0, block.mix, hpP);
      return hatToDensity(node, diff, n, step);
    }
    if (block.kind === "z") {
      var zb = zBlockBounds(block.items);
      if (zb.hi - zb.lo <= 1e-9) {
        f = new Float64Array(n);
        depositMass(f, grid, 0.5 * (zb.lo + zb.hi), 1.0);
        return f;
      }
      var dist = buildSumDist(block.items, true);
      var ac = dist.atomCum;
      f = densityFromCdf(function (x) {
        return dist.cdf(x) - (ac ? atomStepCDF(ac, x) : 0);
      }, grid);
      if (ac) for (i = 0; i < ac.av.length; i++) depositMass(f, grid, ac.av[i], ac.cum[i + 1] - ac.cum[i]);
      return f;
    }
    var sb = supportBoundsHits(block.items);
    var dmgScale = Math.abs(hpP.Htil) * Math.abs(Math.exp(sb.hi) - Math.exp(sb.lo));
    if (dmgScale <= 1e-9 || sb.hi - sb.lo <= 1e-12) {
      f = new Float64Array(n);
      depositMass(f, grid, hpP.Htil * (1.0 - Math.exp(0.5 * (sb.lo + sb.hi))), 1.0);
      return f;
    }
    var pd = buildProductDist(block.items, hpP, true);
    var dAt = null;
    if (pd.atomCum) {
      // ln π の原子 → ダメージ位置 (昇順に並べ直して階段 CDF を作る)
      var pts = [];
      for (k = 0; k < pd.atomCum.av.length; k++) {
        pts.push([hpP.Htil * (1.0 - Math.exp(pd.atomCum.av[k])),
                  pd.atomCum.cum[k + 1] - pd.atomCum.cum[k]]);
      }
      pts.sort(function (x, y) { return x[0] - y[0]; });
      dAt = { av: [], cum: [0.0] };
      for (k = 0; k < pts.length; k++) {
        dAt.av.push(pts[k][0]);
        dAt.cum.push(dAt.cum[k] + pts[k][1]);
      }
    }
    f = densityFromCdf(function (d) {
      return pd.cdf(d) - (dAt ? atomStepCDF(dAt, d) : 0);
    }, grid);
    if (dAt) for (i = 0; i < dAt.av.length; i++) depositMass(f, grid, dAt.av[i], dAt.cum[i + 1] - dAt.cum[i]);
    return f;
  }

  /** 最も狭い連続成分のダメージ規模 (グリッド解像度の決定用)。 */
  function minFeatureWidth(hits, sp, hpP) {
    var wMin = Infinity;
    var fac = Math.abs(hpP.Htil * hpP.beta);
    for (var i = 0; i < hits.length; i++) {
      var mix = hits[i].mix, kind = sp.kinds[i];
      for (var j = 0; j < mix.length; j++) {
        var c = mix[j];
        if (!(c.hi > c.lo)) continue;
        var w;
        if (kind === "d") {
          var ma = hpMult(sp.pre[i][0], hpP), mb = hpMult(sp.pre[i][1], hpP);
          w = Math.max(Math.abs(decay(ma * c.hi) - decay(ma * c.lo)),
                       Math.abs(decay(mb * c.hi) - decay(mb * c.lo)));
        } else {
          w = (c.hi - c.lo) * (kind === "y" ? fac : 1.0);
        }
        if (w > 0 && w < wMin) wMin = w;
      }
    }
    return wMin;
  }

  function propagate(blocks, hpP, grid) {
    var step = grid[1] - grid[0];
    var f = firstBlockDensity(blocks[0], hpP, grid);
    for (var bi = 1; bi < blocks.length; bi++) {
      f = kernelForward(f, grid, blockKernel(blocks[bi], hpP, step), hpP);
    }
    return f;
  }
  function uniformGrid(a, b, n) {
    var grid = new Float64Array(n), step = (b - a) / (n - 1);
    for (var j = 0; j < n; j++) grid[j] = a + j * step;
    return grid;
  }
  function densityMoments(f, grid) {
    var n = grid.length, step = grid[1] - grid[0], m0 = 0, m1 = 0, m2 = 0;
    for (var j = 0; j < n; j++) {
      var m = f[j] * trapW(j, n, step);
      m0 += m; m1 += m * grid[j]; m2 += m * grid[j] * grid[j];
    }
    if (!(m0 > 0)) return { mean: 0, var: 0 };
    m1 /= m0; m2 /= m0;
    return { mean: m1, var: Math.max(m2 - m1 * m1, 0) };
  }

  function buildMixedDist(groups, hpP, hits, sp) {
    hits = hits || hitSeq(groups);
    sp = sp || statePass(hits, hpP);
    var blocks = mixedBlocks(hits, sp.kinds, hpP.beta);
    var decayed = sp.kinds.indexOf("d") >= 0;
    var wMin = minFeatureWidth(hits, sp, hpP);
    // 下端は中間状態 (累積 0 から立ち上がる) を覆うため 0。上端のみ ±13σ 窓。
    var a = Math.min(0, sp.lo), mm;
    if (decayed) {
      // 倍率 → 減衰の d ヒットがあると閉形式のモーメントが無いので、台全体の
      // 粗いグリッドで 1 度伝播して平均・分散を得てから窓を決める。
      var b0 = sp.hi > a ? sp.hi : a + Math.max(1, Math.abs(a) * 1e-9);
      var nc = MIXED_COARSE_MIN;
      if (isFinite(wMin) && wMin > 0) {
        nc = Math.max(MIXED_COARSE_MIN, Math.min(MIXED_COARSE_MAX, Math.ceil((b0 - a) / (wMin / 4)) + 1));
      }
      var gc = uniformGrid(a, b0, nc);
      mm = densityMoments(propagate(blocks, hpP, gc), gc);
    } else {
      mm = mixedMoments(hits, hpP);
    }
    var std = Math.sqrt(mm.var);
    var b = std > 0 ? Math.min(sp.hi, mm.mean + MIXED_WINDOW_SIGMA * std) : sp.hi;
    if (b - a <= 0) b = a + Math.max(1, Math.abs(a) * 1e-9);

    // グリッド解像度: 最も狭い連続成分 (ダメージ規模) を ~8 点で解像
    var n = MIXED_GRID_MIN, j;
    if (isFinite(wMin) && wMin > 0) {
      n = Math.max(MIXED_GRID_MIN,
                   Math.min(MIXED_GRID_MAX, Math.ceil((b - a) / (wMin / 8)) + 1));
    }
    var grid = uniformGrid(a, b, n);
    var step = grid[1] - grid[0];
    var f = propagate(blocks, hpP, grid);

    var cum = new Float64Array(n);
    for (j = 1; j < n; j++) cum[j] = cum[j - 1] + 0.5 * (f[j - 1] + f[j]) * step;
    var total = cum[n - 1];
    if (total > 0) {
      for (j = 0; j < n; j++) { cum[j] /= total; f[j] /= total; }
    }
    if (decayed) { mm = densityMoments(f, grid); std = Math.sqrt(mm.var); }

    function interpUniform(vals, x, left, right) {
      var t = (x - a) / step;
      if (t <= 0) return left;
      if (t >= n - 1) return right;
      var i0 = Math.floor(t), fr = t - i0;
      return vals[i0] * (1 - fr) + vals[i0 + 1] * fr;
    }

    return {
      kind: "mixed", a: a, b: b, decayed: decayed,
      supportLo: sp.lo, supportHi: sp.hi,
      mean: mm.mean, std: std,
      cdf: function (x) {
        if (x < this.supportLo) return 0.0;
        if (x >= this.supportHi) return 1.0;
        return Math.min(1, Math.max(0, interpUniform(cum, x, 0.0, 1.0)));
      },
      pdf: function (x) {
        if (x < this.supportLo || x > this.supportHi) return 0.0;
        return Math.max(0, interpUniform(f, x, 0.0, 0.0));
      },
    };
  }

  // ===========================================================================
  // 公開 API
  // ===========================================================================
  function hpParams(hp) {
    var H = parseFloat(hp.H), H1 = parseFloat(hp.H1), R0 = parseFloat(hp.R0), R1 = parseFloat(hp.R1);
    var dR = R1 - R0, beta = dR / H;
    return { H: H, H1: H1, R0: R0, R1: R1, dR: dR, beta: beta, Htil: H1 + R0 / beta };
  }

  /**
   * カード設定から分布オブジェクトを構築する。
   * opts: {indices, params, globalCrit, globalEvade, globalStability, damageMode, hpMode, hp}
   *   hpMode === 'on' のとき、カード別の「HP依存」フラグ (hp_dep) に応じて
   *   全依存=積モデル / 依存なし=和モデル / 混在=混在モデル (グリッドDP)。
   *   全依存でも、倍率を掛けた後に減衰が掛かりうるヒットがあれば積の構造が
   *   壊れるので混在モデル (グリッドDP) で解く。
   * 返り値は {kind, mean, std, supportLo, supportHi, dMax?, cdf(x), pdf(x)}。
   */
  ns.cos.buildDist = function (opts) {
    var groups = buildGroups(opts.indices, opts.params, opts.globalCrit, opts.globalEvade, opts.damageMode, opts.globalStability);
    if (!groups.length) return null;
    if (opts.hpMode === "on") {
      var hp = hpParams(opts.hp);
      var anyDep = groups.some(function (g) { return g.hpDep; });
      var allDep = groups.every(function (g) { return g.hpDep; });
      if (hp.beta === 0) {
        // β=0 (R1=R0): HP依存ヒットは倍率一定 R0 の通常ダメージ g(R0·x) へ退化 → 和モデル
        var conv = groups.map(function (g) {
          return g.hpDep ? { mix: decayedScaledMixture(g.rawMix, hp.R0), count: g.count } : g;
        });
        return buildSumDist(conv, true);
      }
      if (!anyDep) return buildSumDist(groups, true);
      var hits = hitSeq(groups);
      var sp = statePass(hits, hp);
      if (allDep && sp.kinds.indexOf("d") < 0) {
        var ygroups = groups.map(function (gr) { return { ymix: yMixture(gr.rawMix, hp.beta), count: gr.count }; });
        return buildProductDist(ygroups, hp, true);
      }
      return buildMixedDist(groups, hp, hits, sp);
    }
    return buildSumDist(groups, true);
  };
  ns.cos.hpDepFlag = hpDepFlag;
  // cos_accumulate.js (蓄積スキル) がカード→混合の展開を共用する。
  ns.cos.buildGroups = buildGroups;

  /** 分布を細グリッド上の {x, pdf, cdf} に評価する (図用)。 */
  ns.cos.distribution = function (opts, nGrid) {
    var dist = ns.cos.buildDist(opts);
    if (!dist) return null;
    nGrid = nGrid || 600;
    var lo = dist.supportLo, hi = dist.supportHi;
    // 和・混在モデルは描画範囲を [mean±k·σ] ∩ サポートに絞る (台が広いと粗くなるため)
    if ((dist.kind === "sum" || dist.kind === "mixed") && dist.std > 0) {
      lo = Math.max(lo, dist.mean - 8 * dist.std);
      hi = Math.min(hi, dist.mean + 8 * dist.std);
    }
    var x = new Float64Array(nGrid), pdf = new Float64Array(nGrid), cdf = new Float64Array(nGrid);
    var step = (hi - lo) / (nGrid - 1);
    for (var i = 0; i < nGrid; i++) {
      var xi = lo + i * step;
      x[i] = xi; pdf[i] = dist.pdf(xi); cdf[i] = dist.cdf(xi);
    }
    return {
      x: Array.prototype.slice.call(x),
      pdf: Array.prototype.slice.call(pdf),
      cdf: Array.prototype.slice.call(cdf),
      mean: dist.mean, std: dist.std,
      supportLo: dist.supportLo, supportHi: dist.supportHi,
    };
  };

  /**
   * 足切り用の CDF テーブル {grid, cdf, min, max} (JSON シリアライズ可)。
   * grid 上の単調 CDF を保持し、exceedanceProb / valueAtExceedance で補間する。
   */
  ns.cos.cdfTable = function (opts, nGrid) {
    var dist = ns.cos.buildDist(opts);
    if (!dist) return { grid: [], cdf: [], min: 0, max: 0 };
    nGrid = nGrid || 2000;
    var lo = dist.supportLo, hi = dist.supportHi;
    var grid = new Array(nGrid), cdf = new Array(nGrid);
    var step = (hi - lo) / (nGrid - 1);
    for (var i = 0; i < nGrid; i++) {
      var xi = lo + i * step;
      grid[i] = xi; cdf[i] = dist.cdf(xi);
    }
    return { grid: grid, cdf: cdf, min: lo, max: hi, mean: dist.mean };
  };

  // CDF テーブル補間 (grid 昇順, cdf 単調非減少)
  function interpCdf(table, x) {
    var grid = table.grid, cdf = table.cdf, n = grid.length;
    if (!n) return 0;
    if (x <= grid[0]) return cdf[0];
    if (x >= grid[n - 1]) return cdf[n - 1];
    var lo = 0, hi = n - 1;
    while (hi - lo > 1) { var mid = (lo + hi) >> 1; if (grid[mid] <= x) lo = mid; else hi = mid; }
    var t = (x - grid[lo]) / (grid[hi] - grid[lo]);
    return cdf[lo] + t * (cdf[hi] - cdf[lo]);
  }
  // 超過確率 P(X >= x) を % で返す
  ns.cos.exceedanceProb = function (table, threshold) {
    if (!table || !table.grid || !table.grid.length) return 0;
    var c = interpCdf(table, threshold);
    return Math.round((1 - c) * 10000) / 100;
  };
  // 指定超過確率に対応するダメージ (単調 CDF を逆引き)
  ns.cos.valueAtExceedance = function (table, exceedancePct) {
    var grid = table.grid, cdf = table.cdf, n = grid ? grid.length : 0;
    if (!n) return 0;
    var targetCdf = 1 - exceedancePct / 100;
    if (targetCdf <= cdf[0]) return Math.round(grid[0]);
    if (targetCdf >= cdf[n - 1]) return Math.round(grid[n - 1]);
    var lo = 0, hi = n - 1;
    while (hi - lo > 1) { var mid = (lo + hi) >> 1; if (cdf[mid] <= targetCdf) lo = mid; else hi = mid; }
    var denom = cdf[hi] - cdf[lo];
    var t = denom > 0 ? (targetCdf - cdf[lo]) / denom : 0;
    return Math.round(grid[lo] + t * (grid[hi] - grid[lo]));
  };

  // ソート済み MC サンプル → {grid, cdf, min, max} (MC 経路を COS と同じ表に揃える)
  ns.cos.tableFromSamples = function (sortedSamples, nGrid) {
    var n = sortedSamples.length;
    if (!n) return { grid: [], cdf: [], min: 0, max: 0 };
    nGrid = nGrid || 2000;
    var lo = sortedSamples[0], hi = sortedSamples[n - 1];
    var grid = new Array(nGrid), cdf = new Array(nGrid);
    var step = (hi - lo) / (nGrid - 1);
    for (var i = 0; i < nGrid; i++) {
      var xi = lo + i * step;
      // 経験 CDF: searchsorted(side='right')/n
      var a = 0, b = n;
      while (a < b) { var mid = (a + b) >> 1; if (sortedSamples[mid] <= xi) a = mid + 1; else b = mid; }
      grid[i] = xi; cdf[i] = a / n;
    }
    return { grid: grid, cdf: cdf, min: lo, max: hi };
  };
})();
