/* 具身智能实验台 · 仿真引擎（纯函数，无 DOM 依赖）
 * 两连杆机械臂去够一个固定目标：
 *   - 离身模式：只在开局算一次关节角，之后盲执行，不再看世界；
 *   - 具身模式：每个控制周期用带噪声、带延迟的实测位置修正指令。
 * 世界端始终有伺服抖动与漂移（disturb），用来模拟"真实世界不听话"。
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.SIM = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var L1 = 20, L2 = 18;          // 连杆长度（cm）
  var LIMIT = 2.0;               // 命中判定：末端离目标 2 cm 以内

  function mulberry32(a) {
    return function () {
      a |= 0; a = a + 0x6D2B79F5 | 0;
      var t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }
  function gaussFactory(rng) {
    var spare = null;
    return function () {
      if (spare !== null) { var s = spare; spare = null; return s; }
      var u = 0, v = 0;
      while (u === 0) u = rng();
      while (v === 0) v = rng();
      var m = Math.sqrt(-2 * Math.log(u));
      spare = m * Math.sin(2 * Math.PI * v);
      return m * Math.cos(2 * Math.PI * v);
    };
  }

  function fk(t1, t2) {
    var e = { x: L1 * Math.cos(t1), y: L1 * Math.sin(t1) };
    return {
      x: e.x + L2 * Math.cos(t1 + t2),
      y: e.y + L2 * Math.sin(t1 + t2),
      elbow: e
    };
  }

  function ik(x, y) {
    var r = Math.hypot(x, y);
    var rmax = (L1 + L2) * 0.999, rmin = Math.abs(L1 - L2) + 0.5;
    if (r > rmax) { x *= rmax / r; y *= rmax / r; r = rmax; }
    if (r < rmin) { x *= rmin / r; y *= rmin / r; r = rmin; }
    var c2 = (r * r - L1 * L1 - L2 * L2) / (2 * L1 * L2);
    c2 = Math.max(-1, Math.min(1, c2));
    var t2 = -Math.acos(c2);                                  // 肘向上
    var t1 = Math.atan2(y, x) - Math.atan2(L2 * Math.sin(t2), L1 + L2 * Math.cos(t2));
    return { t1: t1, t2: t2 };
  }

  function jacobian(t1, t2) {
    var s1 = Math.sin(t1), c1 = Math.cos(t1);
    var s12 = Math.sin(t1 + t2), c12 = Math.cos(t1 + t2);
    return [
      [-L1 * s1 - L2 * s12, -L2 * s12],
      [L1 * c1 + L2 * c12, L2 * c12]
    ];
  }

  /* 用阻尼最小二乘把任务空间误差换成关节增量 */
  function solveJointDelta(t1, t2, ex, ey) {
    var J = jacobian(t1, t2);
    var a = J[0][0], b = J[0][1], c = J[1][0], d = J[1][1];
    var det = a * d - b * c;
    var lam = 0.02;
    if (Math.abs(det) < 1e-4) { det = (det < 0 ? -1 : 1) * 1e-4; }
    // (J^T J + λI)^-1 J^T e
    var jtj00 = a * a + c * c + lam, jtj01 = a * b + c * d;
    var jtj10 = jtj01, jtj11 = b * b + d * d + lam;
    var d2 = jtj00 * jtj11 - jtj01 * jtj10;
    var gx = a * ex + c * ey, gy = b * ex + d * ey;
    return {
      dt1: (jtj11 * gx - jtj01 * gy) / d2,
      dt2: (-jtj10 * gx + jtj00 * gy) / d2
    };
  }

  var DEFAULTS = {
    mode: 'embodied',   // 'embodied' | 'disembodied'
    hz: 30,             // 感知/控制频率
    noiseCm: 0.6,       // 传感器噪声（cm）
    delayMs: 60,        // 感知到动作的延迟（ms）
    disturb: 0.45,      // 世界不听话的程度 0..1
    dur: 4.0,           // 单次时长（秒）
    target: { x: 25, y: 22 }
  };

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

  /* 跑一次：返回轨迹、误差、是否命中 */
  function episode(params, seed) {
    var p = {};
    for (var k in DEFAULTS) p[k] = DEFAULTS[k];
    if (params) for (var k2 in params) p[k2] = params[k2];

    var rng = mulberry32(seed >>> 0);
    var g = gaussFactory(rng);

    var hz = clamp(p.hz, 1, 120);
    var dt = 1 / hz;
    var delay = clamp(p.delayMs, 0, 1000) / 1000;
    var noise = Math.max(0, p.noiseCm);
    var dist = clamp(p.disturb, 0, 1);
    var tx = p.target.x, ty = p.target.y;

    var pose = ik(tx, ty);                 // 理想解
    var c1 = 0.30, c2 = -0.55;             // 指令角（初始姿态，故意离解远一点）
    var b1 = 0, b2 = 0;                    // 世界端漂移
    var maxStep = 3.3 * dt;                // 每周期最大关节增量（rad），按关节速度限幅
    // 闭环增益：按"收敛时间"折算，低频率时单步走得猛、高频时单步走得细
    var gain = Math.min(0.9, Math.max(0.06, 6 * dt));
    var drift = 0.010 * dist * Math.sqrt(dt * 30);  // 每秒漂移量稳定，不随频率翻倍

    var buf = [];                          // 感知历史 {t,x,y}
    var trail = [];
    var ticks = 0;
    var success = false;
    var finalErr = 0;

    var total = Math.round(p.dur * hz);
    var bumpT = 2.2, bumped = false, bumpAt = -1;
    for (var i = 0; i <= total; i++) {
      var t = i * dt;

      // —— 世界：真实角 = 指令角 + 漂移 + 伺服噪声
      if (i > 0) {
        b1 += g() * drift;
        b2 += g() * drift;
      }
      // 中途世界变了一下（相当于杯子被碰歪 / 桌面晃了一下），盲执行看不见
      if (!bumped && t >= bumpT) {
        bumped = true; bumpAt = t;
        var mag = 0.22 * dist;
        b1 += g() * mag;
        b2 += g() * mag;
      }
      var t1 = c1 + b1 + g() * 0.0015;
      var t2 = c2 + b2 + g() * 0.0015;
      var ee = fk(t1, t2);

      // —— 感知：末端位置 + 传感器噪声，入缓冲
      buf.push({ t: t, x: ee.x + g() * noise, y: ee.y + g() * noise });

      trail.push({ t: t, x: ee.x, y: ee.y, cmd1: c1, cmd2: c2 });

      if (i === total) { finalErr = Math.hypot(tx - ee.x, ty - ee.y); break; }

      // —— 决策
      if (p.mode === 'disembodied') {
        // 只在开局规划一次，之后照着走，不再看世界
        var d1 = clamp(pose.t1 - c1, -maxStep, maxStep);
        var d2 = clamp(pose.t2 - c2, -maxStep, maxStep);
        c1 += d1; c2 += d2;
      } else {
        // 闭环：取 delay 之前的实测值，算误差，修正指令
        var tWant = t - delay;
        var m = buf[0];
        for (var j = buf.length - 1; j >= 0; j--) {
          if (buf[j].t <= tWant) { m = buf[j]; break; }
        }
        var ex = tx - m.x, ey = ty - m.y;
        var dth = solveJointDelta(c1, c2, ex, ey);
        var n1 = clamp(dth.dt1 * gain, -maxStep, maxStep);
        var n2 = clamp(dth.dt2 * gain, -maxStep, maxStep);
        c1 += n1; c2 += n2;
      }
      ticks++;
    }

    success = finalErr <= LIMIT;
    return { success: success, err: finalErr, trail: trail, ticks: ticks, bumpAt: bumpAt };
  }

  function runTrials(params, n, seed0) {
    n = n || 8;
    seed0 = seed0 || 20261202;
    var rows = [], ok = 0, sum = 0;
    for (var i = 0; i < n; i++) {
      var ep = episode(params, seed0 + i * 7919);
      rows.push(ep);
      if (ep.success) ok++;
      sum += ep.err;
    }
    return {
      n: n,
      hits: ok,
      rate: ok / n,
      meanErr: sum / n,
      episodes: rows,
      last: rows[rows.length - 1]
    };
  }

  return {
    L1: L1, L2: L2, LIMIT: LIMIT, DEFAULTS: DEFAULTS,
    fk: fk, ik: ik, jacobian: jacobian, episode: episode, runTrials: runTrials
  };
});
