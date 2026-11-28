/**
 * HP依存ダメージ (積/混在モデル) の JS 移植 (assets/cos.js の ns.cos.buildDist) を
 * Node で呼ぶハーネス。tests/test_hp_decay.py が Python 参照実装と突き合わせる。
 *
 * 入力 (stdin JSON): {cards, globalCrit, globalEvade, damageMode, hp:{H,H1,R0,R1}, xs}
 * 出力 (stdout JSON): {kind, decayed, mean, std, supportHi, cdf:[...]}
 * mc: N を渡すと、同じカードで simulation.js の MC 経路を回した標本平均と、
 *     xs での経験 CDF も返す (cos と MC が同じモデルを解いているかの確認用)。
 */
"use strict";
const path = require("path");
global.window = {};
global.window.dash_clientside = {
  PreventUpdate: new Error("PreventUpdate"),
  no_update: "__no_update__",
  callback_context: { triggered: [] },
};
require(path.join(__dirname, "..", "..", "assets", "cos.js"));
require(path.join(__dirname, "..", "..", "assets", "cos_accumulate.js"));
require(path.join(__dirname, "..", "..", "assets", "simulation.js"));
const ns = global.window.dash_clientside;

let raw = "";
process.stdin.on("data", (d) => (raw += d));
process.stdin.on("end", () => {
  const req = JSON.parse(raw);
  const params = {};
  req.cards.forEach((c, i) => (params[i] = c));
  const indices = req.cards.map((_c, i) => i);
  const dist = ns.cos.buildDist({
    indices, params,
    globalCrit: req.globalCrit, globalEvade: req.globalEvade,
    globalStability: null, damageMode: req.damageMode || "pre_decay",
    hpMode: "on", hp: req.hp,
  });
  const out = {
    kind: dist.kind, decayed: !!dist.decayed, mean: dist.mean, std: dist.std,
    supportHi: dist.supportHi, cdf: req.xs.map((x) => dist.cdf(x)),
  };
  if (req.mc) {
    const samples = ns.sim._simulateMixedForTest(
      indices, params, req.globalCrit, req.globalEvade, req.damageMode || "pre_decay",
      null, req.hp, req.mc);
    let s = 0;
    for (let i = 0; i < samples.length; i++) s += samples[i];
    out.mcMean = s / samples.length;
    out.mcCdf = req.xs.map((x) => {
      let c = 0;
      for (let i = 0; i < samples.length; i++) if (samples[i] <= x) c++;
      return c / samples.length;
    });
  }
  process.stdout.write(JSON.stringify(out));
});
