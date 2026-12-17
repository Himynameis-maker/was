"use strict";

const fs = require("fs");
const path = require("path");
const readline = require("readline");

const AI = require(path.join(__dirname, "./ai_nes_core.js"));
const { NesStageManager } = require(path.join(__dirname, "./stage_builder.js"));

function calcNesTargetHP(ram) {
  let hpSum = 0;
  let targetCount = 0;
  for (let cr = 0; cr < 128; cr++) {
    const t = ram[0x0500 + cr];
    if (!AI.isNesClearTarget(t)) continue;
    targetCount += 1;
    hpSum += (t === 0xD1) ? 1 : (t & 0x07);
  }
  return { hpSum, targetCount };
}

function countUsefulPillars(ram) {
  let cnt = 0;
  for (let r = 1; r < 8; r++) {
    for (let c = 0; c < 16; c++) {
      if (ram[0x0500 + ((r << 4) | c)] === 0xF1 && ram[0x0500 + (((r - 1) << 4) | c)] !== 0x00) {
        cnt += 1;
      }
    }
  }
  return cnt;
}

// 棒立ち対策: 「進捗なし」が続くと罰則が逓増し、上限で打ち切る。
// 割引率 0.996 では 500step 先の時間切れ罰(-2)の現在価値は約 -0.27 しかなく、
// 敵に倒される罰(-12)より「立ち止まる」方が得になってしまう(リスク回避の棒立ち)。
const IDLE_LIMIT = parseInt(process.env.NES_IDLE_LIMIT || "240", 10);   // 0 で無効
const IDLE_GRACE = parseInt(process.env.NES_IDLE_GRACE || "60", 10);

class NesEnvSlot {
  constructor(romBytes, seed, maxSteps) {
    this.mgr = new NesStageManager(romBytes, seed);
    this.maxSteps = maxSteps;
    this.tracker = new AI.VisitTracker();
    this.stageName = "";
    this.stepCount = 0;
    this.epReturn = 0;
    this.prevHP = 0;
    this.prevTargets = 0;
    this.prevGolden = false;
    this.prevUsefulPillars = 0;
    this.enemyKnockdownRewards = 0;
    this.idleSteps = 0;
    this.reset();
  }

  setCurriculum(lvl, maxSteps, realScale) {
    this.mgr.setCurriculumLevel(lvl);
    if (realScale !== undefined && realScale !== null) this.mgr.setRealScale(realScale);
    if (maxSteps) this.maxSteps = maxSteps;
  }

  reset() {
    this.stageName = this.mgr.sampleAndLoad();
    const ram = this.mgr.nes.ram;
    this.tracker.reset();
    const cr = ram[0x030F];
    this.tracker.mark((cr >> 4) & 0x07, cr & 0x0F);

    this.stepCount = 0;
    this.epReturn = 0;
    const st = calcNesTargetHP(ram);
    this.prevHP = st.hpSum;
    this.prevTargets = st.targetCount;
    this.prevGolden = ram[0x005C] !== 0;
    this.prevUsefulPillars = countUsefulPillars(ram);
    this.enemyKnockdownRewards = 0;
    this.idleSteps = 0;

    return AI.encodeNesObservation(ram, this.tracker, 0);
  }

  step(actionIdx) {
    const nes = this.mgr.nes;
    const ram = nes.ram;
    const endSlot = ram[0x0053];

    const prevInactive = [];
    for (let off = 0x40; off < endSlot && off < 0xD0; off += 0x18) {
      const est = ram[0x0300 + off];
      const back = (ram[0x0308 + off] & 0x01) !== 0;
      prevInactive.push(est === 4 || est === 10 || back);
    }

    const res = AI.stepNesActionBatch(nes, actionIdx, this.tracker, AI.MAX_FRAME_SKIP);
    this.stepCount += 1;

    let reward = -0.005;
    let progressed = false;

    const curStat = calcNesTargetHP(ram);
    const hpDrop = Math.max(0, this.prevHP - curStat.hpSum);
    const tgtDrop = Math.max(0, this.prevTargets - curStat.targetCount);
    reward += hpDrop * 1.0 + tgtDrop * 0.8;
    if (hpDrop > 0 || tgtDrop > 0) progressed = true;
    this.prevHP = curStat.hpSum;
    this.prevTargets = curStat.targetCount;

    if (!this.prevGolden && ram[0x005C] !== 0) {
      reward += 2.0;
      this.prevGolden = true;
      progressed = true;
    }

    const curPillars = countUsefulPillars(ram);
    if (curPillars < this.prevUsefulPillars) {
      reward += Math.min(2, this.prevUsefulPillars - curPillars) * 0.35;
      this.prevUsefulPillars = curPillars;
      progressed = true;
    }

    if (this.enemyKnockdownRewards < 4 && prevInactive.length > 0) {
      let idx = 0;
      for (let off = 0x40; off < endSlot && off < 0xD0; off += 0x18, idx++) {
        const est = ram[0x0300 + off];
        const back = (ram[0x0308 + off] & 0x01) !== 0;
        if (!prevInactive[idx] && (est === 4 || est === 10 || back)) {
          reward += 0.25;
          this.enemyKnockdownRewards += 1;
          progressed = true;
          break;
        }
      }
    }

    if (res.newlyVisited > 0) {
      reward += res.newlyVisited * 0.04;
      progressed = true;
    }

    if (IDLE_LIMIT > 0) {
      this.idleSteps = progressed ? 0 : this.idleSteps + 1;
      if (this.idleSteps > IDLE_GRACE) {
        reward -= Math.min(0.06, 0.0015 * (this.idleSteps - IDLE_GRACE));
      }
    }

    const cleared = ram[0x004C] !== 0;
    const pSt = ram[0x0300];
    const failed = !cleared && (pSt === 7 || pSt === 16 || ram[0x0305] !== 0);
    const idleOut = IDLE_LIMIT > 0 && this.idleSteps >= IDLE_LIMIT;
    const truncated = !cleared && !failed && (this.stepCount >= this.maxSteps || idleOut);
    const done = cleared || failed || truncated;

    if (cleared) {
      const speedBonus = 5.0 * Math.max(0, 1.0 - this.stepCount / this.maxSteps);
      reward += 20.0 + speedBonus;
    } else if (failed) {
      reward -= 12.0;
    } else if (truncated) {
      reward -= 2.0;
      if (idleOut) reward -= 6.0;
    }

    this.epReturn += reward;

    let info = null;
    let nextObs = null;
    if (done) {
      info = {
        stageName: this.stageName,
        cleared,
        failed,
        truncated,
        idle: truncated && idleOut,
        steps: this.stepCount,
        epReturn: Number(this.epReturn.toFixed(3)),
        remainTargets: curStat.targetCount
      };
      nextObs = this.reset();
    } else {
      nextObs = AI.encodeNesObservation(ram, this.tracker, this.stepCount / this.maxSteps);
    }

    return {
      obs: nextObs,
      reward,
      terminated: cleared || failed,
      truncated,
      done,
      info
    };
  }
}

function packBatchObservations(obsList) {
  const n = obsList.length;
  const gridLen = AI.GRID_CHANNELS * AI.MAX_ROWS * AI.MAX_COLS;
  const scalarLen = AI.SCALAR_DIM;
  const gridAll = new Float32Array(n * gridLen);
  const scalarAll = new Float32Array(n * scalarLen);

  for (let i = 0; i < n; i++) {
    gridAll.set(obsList[i].grid, i * gridLen);
    scalarAll.set(obsList[i].scalar, i * scalarLen);
  }
  return {
    grid_b64: Buffer.from(gridAll.buffer).toString("base64"),
    scalar_b64: Buffer.from(scalarAll.buffer).toString("base64")
  };
}

// コマンドラインからの単体検証 (--check romPath)
if (process.argv[2] === "--check" && process.argv[3]) {
  const romBytes = fs.readFileSync(process.argv[3]);
  const slot = new NesEnvSlot(romBytes, 42, 320);
  const p1 = slot.mgr.loadRealPhase(0);
  const stat = calcNesTargetHP(slot.mgr.nes.ram);
  console.log("[Check OK]", p1, "state=", slot.mgr.nes.ram[0x0038], "targets=", stat.targetCount, "hp=", stat.hpSum);
  process.exit(0);
}

let envs = [];

const rl = readline.createInterface({
  input: process.stdin,
  crlfDelay: Infinity
});

rl.on("line", (line) => {
  if (!line || !line.trim()) return;
  let msg;
  try {
    msg = JSON.parse(line);
  } catch (err) {
    process.stdout.write(JSON.stringify({ error: "invalid_json", detail: String(err) }) + "\n");
    return;
  }

  if (msg.cmd === "init") {
    try {
      const romBytes = fs.readFileSync(msg.romPath);
      const numEnvs = Math.max(1, msg.numEnvs | 0);
      const maxSteps = Math.max(100, msg.maxSteps | 0 || 320);
      const seedBase = msg.seed || 42;
      const lvl = msg.curriculum || 0.0;

      envs = [];
      const obsList = [];
      for (let i = 0; i < numEnvs; i++) {
        const slot = new NesEnvSlot(romBytes, seedBase + i * 131, maxSteps);
        slot.setCurriculum(lvl, maxSteps, msg.realScale);
        const obs = slot.reset();
        envs.push(slot);
        obsList.push(obs);
      }
      const packed = packBatchObservations(obsList);
      process.stdout.write(JSON.stringify({
        ok: true,
        grid_shape: [AI.GRID_CHANNELS, AI.MAX_ROWS, AI.MAX_COLS],
        scalar_dim: AI.SCALAR_DIM,
        num_actions: AI.NUM_ACTIONS,
        grid_b64: packed.grid_b64,
        scalar_b64: packed.scalar_b64
      }) + "\n");
    } catch (err) {
      process.stdout.write(JSON.stringify({ ok: false, error: String(err && err.stack ? err.stack : err) }) + "\n");
    }
    return;
  }

  if (msg.cmd === "set_curriculum") {
    const lvl = msg.curriculum || 0.0;
    const ms = msg.maxSteps ? Math.max(100, msg.maxSteps | 0) : null;
    for (let i = 0; i < envs.length; i++) {
      envs[i].setCurriculum(lvl, ms, msg.realScale);
    }
    process.stdout.write(JSON.stringify({ ok: true }) + "\n");
    return;
  }

  if (msg.cmd === "step") {
    const actions = msg.actions || [];
    const obsList = [];
    const rewards = new Array(envs.length);
    const terminated = new Array(envs.length);
    const truncated = new Array(envs.length);
    const infos = [];

    for (let i = 0; i < envs.length; i++) {
      const out = envs[i].step(actions[i] | 0);
      obsList.push(out.obs);
      rewards[i] = out.reward;
      terminated[i] = out.terminated;
      truncated[i] = out.truncated;
      if (out.info) infos.push(out.info);
    }

    const packed = packBatchObservations(obsList);
    process.stdout.write(JSON.stringify({
      grid_b64: packed.grid_b64,
      scalar_b64: packed.scalar_b64,
      rewards,
      terminated,
      truncated,
      infos
    }) + "\n");
    return;
  }

  if (msg.cmd === "close") {
    process.stdout.write(JSON.stringify({ ok: true }) + "\n");
    process.exit(0);
  }
});
