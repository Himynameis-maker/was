(function (root) {
  "use strict";

  const MAX_ROWS = 8;
  const MAX_COLS = 16;
  const CENTER_COL = 8;
  const GRID_CHANNELS = 20;
  const SCALAR_DIM = 38;
  const NUM_ACTIONS = 6; // 0:NOOP, 1:RIGHT, 2:LEFT, 3:DOWN, 4:UP, 5:HAMMER(B)
  const MAX_FRAME_SKIP = 4;

  // MiniNES の入力ビット順: 0:A(1), 1:B(2), 2:SEL(4), 3:START(8), 4:UP(16), 5:DOWN(32), 6:LEFT(64), 7:RIGHT(128)
  const NES_A = 1;
  const NES_B = 2;
  const NES_START = 8;
  const NES_UP = 16;
  const NES_DOWN = 32;
  const NES_LEFT = 64;
  const NES_RIGHT = 128;

  const ACTION_TO_BITS = [0, NES_RIGHT, NES_LEFT, NES_DOWN, NES_UP, NES_B];
  const ACTION_NAMES = ["NOOP", "RIGHT", "LEFT", "DOWN", "UP", "HAMMER"];

  // マリオ State ($0300) スロット: 0:待機, 1:歩行, 2:はしご, 3:進入離脱, 4:ハンマー, 5:落下,
  // 6:連続切替, 7:ミス落下, 8:穴飛, 9:はしご飛, 10:被弾落下, 11:スタン, 15/16:ドラム缶捕獲/閉じ込め
  const STATE_SLOTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

  function isNesClearTarget(t) {
    if ((t & 0x80) === 0) return false;
    if (t === 0xB1 || t === 0xF1) return false;
    if ((t & 0xF0) === 0xE0) return false;
    return true;
  }

  function isNesBreakable(t) {
    return (t & 0x80) !== 0;
  }

  function isNesLadder(t) {
    return t === 0x01 || t === 0xD1;
  }

  function isNesCrumblingLadder(t) {
    const base = t & 0xF7;
    return base >= 0x51 && base <= 0x55;
  }

  function isNesHole(t) {
    return t >= 0x09 && t <= 0x0B;
  }

  function isNesFallHole(t) {
    return t >= 0x09 && t <= 0x0C;
  }

  class VisitTracker {
    constructor() {
      this.counts = new Uint16Array(MAX_ROWS * MAX_COLS);
      this.totalVisited = 0;
    }

    reset() {
      this.counts.fill(0);
      this.totalVisited = 0;
    }

    mark(row, col) {
      if (row < 0 || row >= MAX_ROWS) return false;
      const wc = col & 0x0F;
      const idx = (row << 4) | wc;
      const prev = this.counts[idx];
      if (prev < 65535) this.counts[idx] = prev + 1;
      if (prev === 0) {
        this.totalVisited += 1;
        return true;
      }
      return false;
    }

    getNorm(row, col) {
      if (row < 0 || row >= MAX_ROWS) return 0;
      const wc = col & 0x0F;
      const c = this.counts[(row << 4) | wc];
      return c === 0 ? 0 : Math.min(1.0, 0.25 + c * 0.15);
    }
  }

  function encodeNesObservation(ram, tracker, stepRatio = 0) {
    const grid = new Float32Array(GRID_CHANNELS * MAX_ROWS * MAX_COLS);
    const scalar = new Float32Array(SCALAR_DIM);
    const planeSize = MAX_ROWS * MAX_COLS;

    const pState = ram[0x0300];
    const pCr = ram[0x030F];
    const pRow = Math.max(0, Math.min(7, (pCr >> 4) & 0x07));
    const pCol = pCr & 0x0F;

    const putGrid = (ch, r, xIdx, val) => {
      if (val === 0) return;
      grid[ch * planeSize + (r << 4) + xIdx] = val;
    };

    const colToGridX = (col) => {
      let dc = (col & 0x0F) - pCol;
      if (dc > 7) dc -= 16;
      if (dc < -8) dc += 16;
      return dc + CENTER_COL;
    };

    let remainTargets = 0;
    let nearestTargetDist = 1e9;
    let nearestTargetDx = 0;
    let nearestTargetDy = 0;

    // 1. マップ ($0500..$057F) とタイマー ($0580..$05FF) のエンコード
    for (let r = 0; r < MAX_ROWS; r++) {
      for (let xIdx = 0; xIdx < MAX_COLS; xIdx++) {
        const dc = xIdx - CENTER_COL;
        const c = (pCol + dc) & 0x0F;
        const cr = (r << 4) | c;
        const t = ram[0x0500 + cr];
        const tmr = ram[0x0580 + cr];

        if (r === 7) putGrid(0, r, xIdx, 1.0);
        if (t === 0x08 || t === 0x0D) putGrid(1, r, xIdx, 1.0);
        if (isNesFallHole(t)) putGrid(2, r, xIdx, 1.0);
        if (t === 0x01) putGrid(3, r, xIdx, 1.0);

        if (t === 0xD1) {
          putGrid(4, r, xIdx, 1.0);
        } else if (isNesCrumblingLadder(t)) {
          putGrid(4, r, xIdx, (t & 0x07) * 0.2);
        }

        if (isNesClearTarget(t)) {
          putGrid(5, r, xIdx, 1.0);
          remainTargets += 1;
          let dx = c - pCol;
          if (dx > 7) dx -= 16;
          if (dx < -8) dx += 16;
          const dy = r - pRow;
          const dist = Math.abs(dx) + Math.abs(dy) * 1.6;
          if (dist < nearestTargetDist) {
            nearestTargetDist = dist;
            nearestTargetDx = dx;
            nearestTargetDy = dy;
          }
        }

        if (t === 0xA3) putGrid(6, r, xIdx, 1.0);
        else if (t === 0x92 || t === 0xA2) putGrid(6, r, xIdx, 2 / 3);
        else if (t === 0xC1 || t === 0x91 || t === 0xA1 || t === 0xD1) putGrid(6, r, xIdx, 1 / 3);

        if (t === 0xB1) putGrid(7, r, xIdx, 1.0);

        if (t === 0xF1) {
          putGrid(8, r, xIdx, 1.0);
        } else if ((t & 0xF0) === 0x70 || t === 0x0C) {
          putGrid(8, r, xIdx, 0.5);
        }

        if (t === 0xE1) {
          putGrid(9, r, xIdx, 1.0);
        } else if ((t & 0xF0) === 0x60) {
          putGrid(9, r, xIdx, 0.8);
        } else if (t === 0x04 || t === 0x05 || t === 0x07) {
          putGrid(9, r, xIdx, 0.4);
        }

        // ch10: マリオに対する危険エフェクト（爆風・崩壊煙・ドア開き始め・鉄柱崩壊）
        if ((t & 0x80) === 0 && t >= 0x10 && t <= 0x7F) {
          const nib = t & 0xF0;
          const stage = t & 0x07;
          const byEnemySide = (t & 0x08) !== 0;
          if (t === 0x31) {
            putGrid(10, r, xIdx, 1.0); // 無差別爆風
          } else if (nib === 0x30) {
            putGrid(10, r, xIdx, byEnemySide ? 1.0 : 0.4);
          } else if (stage >= 2 && byEnemySide) {
            putGrid(10, r, xIdx, 0.9);
          } else if (nib === 0x50 && stage <= 2 && r < 7 && (ram[0x0500 + ((r + 1) << 4) + c] & 0xF0) === 0x50) {
            putGrid(10, r, xIdx, 0.9);
          }
        }

        if (tracker) putGrid(17, r, xIdx, tracker.getNorm(r, c));
        if (tmr > 0) putGrid(18, r, xIdx, Math.min(1.0, tmr / 10.0));
        if (c === 0 || c === 15) putGrid(19, r, xIdx, 1.0);
      }
    }

    // 2. ch11: マリオ位置
    putGrid(11, pRow, CENTER_COL, 1.0);

    // 3. ch12: 親方位置 ($0320)
    const hState = ram[0x0320];
    const hunterExists = hState !== 0xFF;
    let hunterDisabled = 0.0;
    if (hunterExists) {
      const hCr = ram[0x032F];
      const hr = Math.max(0, Math.min(7, (hCr >> 4) & 0x07));
      const hc = hCr & 0x0F;
      const hx = colToGridX(hc);
      const isDis = hState === 10 || hState === 11 || hState === 15 || hState === 16;
      hunterDisabled = isDis ? 1.0 : 0.0;
      putGrid(12, hr, hx, isDis ? 0.35 : 1.0);
    }

    // 4. ch13..15: ザコ敵 (最大6体: $40, $58, $70, $88, $A0, $B8)
    const endSlot = ram[0x0053];
    const allBackStop = (ram[0x0317] & 0x08) !== 0;
    let nearestEnemyDist = 1.0;
    const px = ram[0x0309];
    const py = ram[0x0315];

    if (endSlot > 0x40 && endSlot <= 0xD0) {
      for (let off = 0x40; off < endSlot; off += 0x18) {
        const eState = ram[0x0300 + off];
        if (eState === 0xFF || eState === 0x0D) continue;
        const eCr = ram[0x030F + off];
        const er = Math.max(0, Math.min(7, (eCr >> 4) & 0x07));
        const ec = eCr & 0x0F;
        const exGrid = colToGridX(ec);
        const isBack = (ram[0x0308 + off] & 0x01) !== 0;
        const inactive = eState === 4 || eState === 10 || eState === 13 || eState === 15 || eState === 16;

        if (isBack) {
          putGrid(15, er, exGrid, Math.max(grid[15 * planeSize + (er << 4) + exGrid], inactive ? 0.4 : 1.0));
        } else {
          putGrid(13, er, exGrid, Math.max(grid[13 * planeSize + (er << 4) + exGrid], inactive ? 0.25 : 1.0));
          // 速度マスク(1のビット数/8)を危険度・速さ特徴として記録
          let mask = ram[0x0304 + off];
          let bits = 0;
          for (let b = 0; b < 8; b++) { bits += (mask & 1); mask >>>= 1; }
          putGrid(14, er, exGrid, Math.max(grid[14 * planeSize + (er << 4) + exGrid], bits / 8.0));

          if (!inactive && !allBackStop) {
            let dxPx = Math.abs(ram[0x0309 + off] - px);
            if (dxPx > 128) dxPx = 256 - dxPx;
            const dyPx = Math.abs(ram[0x0315 + off] - py);
            const nd = Math.min(1.0, (dxPx / 16 + dyPx / 16) / 14.0);
            if (nd < nearestEnemyDist) nearestEnemyDist = nd;
          }
        }
      }
    }

    // 5. ch16: 火の玉 ($03D0)
    const fbState = ram[0x03D0];
    let fireballSameRow = 0.0;
    let fireballRelX = 0.0;
    if (ram[0x005F] !== 0 && (fbState === 1 || fbState === 2)) {
      const fbX = ram[0x03D9];
      const fbY = ram[0x03E5];
      const fbCol = ((fbX + 8) >> 4) & 0x0F;
      const fbRow = Math.max(0, Math.min(7, Math.floor((fbY - 32) / 32)));
      putGrid(16, fbRow, colToGridX(fbCol), fbState === 2 ? 1.0 : 0.5);
      if (fbRow === pRow) fireballSameRow = fbState === 2 ? 1.0 : 0.5;
      let dx = fbCol - pCol;
      if (dx > 7) dx -= 16;
      if (dx < -8) dx += 16;
      fireballRelX = Math.max(-1.0, Math.min(1.0, dx / 8.0));
    }

    // 6. スカラー特徴 (SCALAR_DIM = 38)
    scalar[0] = (px & 0x0F) / 15.0;
    scalar[1] = (py & 0x1F) / 31.0;
    scalar[2] = (ram[0x0308] & 1) ? 1.0 : -1.0;
    scalar[3] = pRow / 7.0;

    for (let i = 0; i < STATE_SLOTS.length; i++) {
      if (pState === STATE_SLOTS[i]) {
        scalar[4 + i] = 1.0;
        break;
      }
    }
    scalar[16] = (pState === 15 || pState === 16) ? 1.0 : 0.0;

    scalar[17] = (ram[0x0317] & 2) ? 1.0 : 0.0;
    scalar[18] = ram[0x005C] ? 1.0 : 0.0;
    const prom = ram[0x030D];
    scalar[19] = prom / 32.0;

    const curT = ram[0x0500 + ((pRow << 4) | pCol)];
    const belowT = pRow < 7 ? ram[0x0500 + (((pRow + 1) << 4) | pCol)] : 0;
    const isContSeg = pRow < 7 && isNesLadder(curT) && (curT === belowT || (curT === 0xD1 && isNesCrumblingLadder(belowT)));
    const canExitHoriz = (pState === 6 && prom < 10) || (pState === 2 && (prom < 10 || (prom >= 31 && isContSeg)));
    scalar[20] = canExitHoriz ? 1.0 : 0.0;

    const inAlign = ((px + 6) & 0x0F) < 12 && !(ram[0x0317] & 2) && !isNesHole(curT);
    scalar[21] = (inAlign && pRow > 0 && isNesLadder(curT)) ? 1.0 : 0.0;
    scalar[22] = (inAlign && pRow < 7 && isNesLadder(belowT)) ? 1.0 : 0.0;

    const canHammerBase = pState !== 4 && pState !== 7 && pState !== 10 && pState !== 11 && pState !== 15 && pState !== 16;
    const onContLadder = isNesLadder(curT) && pRow < 7 && curT === belowT;
    scalar[23] = (canHammerBase && !onContLadder && isNesBreakable(curT)) ? 1.0 : 0.0;
    scalar[24] = isNesClearTarget(curT) ? 1.0 : 0.0;
    scalar[25] = curT === 0xF1 ? 1.0 : 0.0;
    scalar[26] = curT === 0xB1 ? 1.0 : 0.0;
    scalar[27] = Math.min(1.0, remainTargets / 30.0);
    scalar[28] = allBackStop ? 1.0 : 0.0;
    scalar[29] = hunterExists ? 1.0 : 0.0;
    scalar[30] = hunterDisabled;
    scalar[31] = remainTargets > 0 ? Math.max(-1.0, Math.min(1.0, nearestTargetDx / 8.0)) : 0.0;
    scalar[32] = remainTargets > 0 ? Math.max(-1.0, Math.min(1.0, nearestTargetDy / 7.0)) : 0.0;
    scalar[33] = nearestEnemyDist;
    scalar[34] = fireballSameRow;
    scalar[35] = fireballRelX;
    scalar[36] = (pState === 0 || pState === 1 || pState === 2) ? 1.0 : 0.0;
    scalar[37] = Math.max(0.0, Math.min(1.0, stepRatio));

    return { grid, scalar };
  }

  function isNesEpisodeEnded(ram) {
    if (ram[0x004C] !== 0) return true; // クリア
    const st = ram[0x0300];
    if (st === 7 || st === 16 || ram[0x0305] !== 0) return true; // ミス / ドラム缶閉じ込め
    return false;
  }

  function shouldBreakNesStepEarly(prevState, ram) {
    if (isNesEpisodeEnded(ram)) return true;
    const st = ram[0x0300];
    const prom = ram[0x030D];
    if (prevState === 6 && st === 2 && prom >= 31) return true;
    if (prevState !== 0 && prevState !== 1 && st === 0) return true;
    return false;
  }

  function stepNesActionBatch(nes, actionIdx, tracker, maxSkip = MAX_FRAME_SKIP) {
    const act = Math.max(0, Math.min(NUM_ACTIONS - 1, actionIdx | 0));
    const ram = nes.ram;
    let frames = 0;
    let newlyVisited = 0;
    let sawHammerReset = false;

    for (let i = 0; i < maxSkip; i++) {
      let bits = ACTION_TO_BITS[act];
      if (act === 5) {
        const prevBtnHeld = (ram[0x0018] & 0xC0) !== 0; // NES RAM $18 の A/B 押下継続状態
        if (prevBtnHeld && !sawHammerReset) {
          bits = 0;
          sawHammerReset = true;
        } else if (i > 0 && !sawHammerReset) {
          bits = 0;
        } else if (i > 1) {
          bits = 0;
        }
      }

      const prevState = ram[0x0300];
      nes.frame(bits);
      frames += 1;

      const curSt = ram[0x0300];
      if (tracker && curSt !== 7 && curSt !== 15 && curSt !== 16) {
        const cr = ram[0x030F];
        if (tracker.mark((cr >> 4) & 0x07, cr & 0x0F)) {
          newlyVisited += 1;
        }
      }

      if (i < maxSkip - 1 && shouldBreakNesStepEarly(prevState, ram)) {
        break;
      }
      if (isNesEpisodeEnded(ram)) {
        break;
      }
    }

    return {
      frames,
      newlyVisited,
      done: isNesEpisodeEnded(ram)
    };
  }

  // 純粋JSニューラルネット推論器 (PyTorch Actor-GRU と完全一致)
  function toF32(arr) {
    if (!arr) return null;
    return arr instanceof Float32Array ? arr : new Float32Array(arr);
  }

  function conv2dRelu(input, inC, inH, inW, weight, bias, outC, kSize, stride, pad) {
    const outH = Math.floor((inH + 2 * pad - kSize) / stride) + 1;
    const outW = Math.floor((inW + 2 * pad - kSize) / stride) + 1;
    const out = new Float32Array(outC * outH * outW);
    const inPlane = inH * inW;
    const outPlane = outH * outW;
    const wPerOut = inC * kSize * kSize;

    for (let oc = 0; oc < outC; oc++) {
      const bVal = bias[oc];
      const wBaseOc = oc * wPerOut;
      const outBaseOc = oc * outPlane;
      for (let oy = 0; oy < outH; oy++) {
        const iyBase = oy * stride - pad;
        for (let ox = 0; ox < outW; ox++) {
          const ixBase = ox * stride - pad;
          let sum = bVal;
          for (let ic = 0; ic < inC; ic++) {
            const inBaseIc = ic * inPlane;
            const wBaseIc = wBaseOc + ic * kSize * kSize;
            for (let ky = 0; ky < kSize; ky++) {
              const iy = iyBase + ky;
              if (iy < 0 || iy >= inH) continue;
              const inRowBase = inBaseIc + iy * inW;
              const wRowBase = wBaseIc + ky * kSize;
              for (let kx = 0; kx < kSize; kx++) {
                const ix = ixBase + kx;
                if (ix < 0 || ix >= inW) continue;
                sum += input[inRowBase + ix] * weight[wRowBase + kx];
              }
            }
          }
          out[outBaseOc + oy * outW + ox] = sum > 0 ? sum : 0;
        }
      }
    }
    return { data: out, c: outC, h: outH, w: outW };
  }

  function linear(input, inDim, weight, bias, outDim, useRelu) {
    const out = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      let sum = bias[o];
      const wBase = o * inDim;
      for (let i = 0; i < inDim; i++) {
        sum += input[i] * weight[wBase + i];
      }
      out[o] = useRelu ? (sum > 0 ? sum : 0) : sum;
    }
    return out;
  }

  function sigmoid(x) {
    if (x >= 0) {
      const z = Math.exp(-x);
      return 1 / (1 + z);
    }
    const z = Math.exp(x);
    return z / (1 + z);
  }

  function gruCellStep(x, h, inDim, hidDim, wIh, wHh, bIh, bHh) {
    const gi = new Float32Array(3 * hidDim);
    const gh = new Float32Array(3 * hidDim);

    for (let row = 0; row < 3 * hidDim; row++) {
      let sumI = bIh[row];
      const wIBase = row * inDim;
      for (let i = 0; i < inDim; i++) sumI += x[i] * wIh[wIBase + i];
      gi[row] = sumI;

      let sumH = bHh[row];
      const wHBase = row * hidDim;
      for (let j = 0; j < hidDim; j++) sumH += h[j] * wHh[wHBase + j];
      gh[row] = sumH;
    }

    const nextH = new Float32Array(hidDim);
    const twoH = 2 * hidDim;
    for (let j = 0; j < hidDim; j++) {
      const r = sigmoid(gi[j] + gh[j]);
      const z = sigmoid(gi[hidDim + j] + gh[hidDim + j]);
      const n = Math.tanh(gi[twoH + j] + r * gh[twoH + j]);
      nextH[j] = (1 - z) * n + z * h[j];
    }
    return nextH;
  }

  class NesActorGRUNet {
    constructor(weightsJson) {
      this.loaded = false;
      this.hidDim = 192;
      this.h = new Float32Array(this.hidDim);
      this.w = null;
      if (weightsJson) this.load(weightsJson);
    }

    load(json) {
      const obj = typeof json === "string" ? JSON.parse(json) : json;
      if (!obj || !obj.weights) {
        throw new Error("重みJSONの形式が正しくありません");
      }
      const src = obj.weights;
      const arch = obj.arch || {};
      this.hidDim = arch.gru_hidden || 192;
      this.w = {
        conv1_w: toF32(src.conv1_w), conv1_b: toF32(src.conv1_b),
        conv2_w: toF32(src.conv2_w), conv2_b: toF32(src.conv2_b),
        conv3_w: toF32(src.conv3_w), conv3_b: toF32(src.conv3_b),
        fc_grid_w: toF32(src.fc_grid_w), fc_grid_b: toF32(src.fc_grid_b),
        fc_scalar_w: toF32(src.fc_scalar_w), fc_scalar_b: toF32(src.fc_scalar_b),
        fc_fuse_w: toF32(src.fc_fuse_w), fc_fuse_b: toF32(src.fc_fuse_b),
        gru_w_ih: toF32(src.gru_w_ih), gru_w_hh: toF32(src.gru_w_hh),
        gru_b_ih: toF32(src.gru_b_ih), gru_b_hh: toF32(src.gru_b_hh),
        actor_w: toF32(src.actor_w), actor_b: toF32(src.actor_b)
      };
      this.resetHidden();
      this.loaded = true;
    }

    resetHidden() {
      this.h = new Float32Array(this.hidDim);
    }

    forward(grid, scalar, options = {}) {
      if (!this.loaded || !this.w) {
        return { action: 0, logits: new Float32Array(NUM_ACTIONS), probs: new Float32Array(NUM_ACTIONS) };
      }
      const w = this.w;
      const c1 = conv2dRelu(grid, GRID_CHANNELS, MAX_ROWS, MAX_COLS, w.conv1_w, w.conv1_b, 32, 3, 1, 1);
      const c2 = conv2dRelu(c1.data, 32, c1.h, c1.w, w.conv2_w, w.conv2_b, 48, 3, 2, 1);
      const c3 = conv2dRelu(c2.data, 48, c2.h, c2.w, w.conv3_w, w.conv3_b, 64, 3, 2, 1);

      const gridFeat = linear(c3.data, 64 * c3.h * c3.w, w.fc_grid_w, w.fc_grid_b, 128, true);
      const scalarFeat = linear(scalar, SCALAR_DIM, w.fc_scalar_w, w.fc_scalar_b, 64, true);

      const cat = new Float32Array(192);
      cat.set(gridFeat, 0);
      cat.set(scalarFeat, 128);

      const fused = linear(cat, 192, w.fc_fuse_w, w.fc_fuse_b, 192, true);
      this.h = gruCellStep(fused, this.h, 192, this.hidDim, w.gru_w_ih, w.gru_w_hh, w.gru_b_ih, w.gru_b_hh);
      const logits = linear(this.h, this.hidDim, w.actor_w, w.actor_b, NUM_ACTIONS, false);

      const temp = options.temperature != null ? Math.max(0.05, options.temperature) : 1.0;
      let maxL = -Infinity;
      for (let i = 0; i < NUM_ACTIONS; i++) if (logits[i] > maxL) maxL = logits[i];
      const probs = new Float32Array(NUM_ACTIONS);
      let sumExp = 0;
      for (let i = 0; i < NUM_ACTIONS; i++) {
        const e = Math.exp((logits[i] - maxL) / temp);
        probs[i] = e;
        sumExp += e;
      }
      for (let i = 0; i < NUM_ACTIONS; i++) probs[i] /= sumExp;

      let action = 0;
      if (options.greedy) {
        let best = -Infinity;
        for (let i = 0; i < NUM_ACTIONS; i++) {
          if (logits[i] > best) { best = logits[i]; action = i; }
        }
      } else {
        const r = Math.random();
        let acc = 0;
        for (let i = 0; i < NUM_ACTIONS; i++) {
          acc += probs[i];
          if (r <= acc || i === NUM_ACTIONS - 1) { action = i; break; }
        }
      }
      return { action, logits, probs };
    }
  }

  class NesAIController {
    constructor(options = {}) {
      this.net = new NesActorGRUNet(options.weights || null);
      this.tracker = new VisitTracker();
      this.enabled = false;
      this.greedy = options.greedy !== false;
      this.temperature = options.temperature != null ? options.temperature : 0.4;
      this.maxEpisodeSteps = options.maxEpisodeSteps || 1500;
      this._pendingAction = 0;
      this._subFrame = 0;
      this._prevState = 0;
      this._sawHammerReset = false;
      this._stepCount = 0;
      this._lastPhase = -1;
      this._lastClear = 0;
      this.lastAction = 0;
    }

    loadWeights(json) {
      this.net.load(json);
      this.resetEpisode();
    }

    hasWeights() {
      return this.net.loaded;
    }

    resetEpisode(ram = null) {
      this.tracker.reset();
      if (ram) {
        const cr = ram[0x030F];
        this.tracker.mark((cr >> 4) & 0x07, cr & 0x0F);
      }
      this.net.resetHidden();
      this._pendingAction = 0;
      this._subFrame = 0;
      this._prevState = ram ? ram[0x0300] : 0;
      this._sawHammerReset = false;
      this._stepCount = 0;
      this.lastAction = 0;
    }

    // ブラウザ側の frame() ループから毎フレーム呼ばれ、現在フレームの入力ビットを返す
    getBitsForFrame(ram) {
      if (!this.enabled || !this.net.loaded || !ram) return 0;

      // プレイ画面 ($37 === 0 && $38 === 5) 以外では自動待機
      if (ram[0x0037] !== 0 || ram[0x0038] !== 5) {
        this._lastPhase = ram[0x0092];
        this._lastClear = ram[0x004C];
        this._subFrame = 0;
        return 0;
      }

      // クリア後やミス後の新規開始を検知して自動リセット
      if (ram[0x0092] !== this._lastPhase || (this._lastClear !== 0 && ram[0x004C] === 0)) {
        this.resetEpisode(ram);
      }
      this._lastPhase = ram[0x0092];
      this._lastClear = ram[0x004C];

      if (isNesEpisodeEnded(ram)) return 0;

      const needDecision = this._subFrame === 0 ||
        this._subFrame >= MAX_FRAME_SKIP ||
        shouldBreakNesStepEarly(this._prevState, ram);

      if (needDecision) {
        const cr = ram[0x030F];
        const st = ram[0x0300];
        if (st !== 7 && st !== 15 && st !== 16) {
          this.tracker.mark((cr >> 4) & 0x07, cr & 0x0F);
        }
        const obs = encodeNesObservation(ram, this.tracker, this._stepCount / this.maxEpisodeSteps);
        const res = this.net.forward(obs.grid, obs.scalar, {
          greedy: this.greedy,
          temperature: this.temperature
        });
        this._pendingAction = res.action;
        this.lastAction = res.action;
        this._subFrame = 0;
        this._sawHammerReset = false;
        this._stepCount += 1;
      }

      let bits = ACTION_TO_BITS[this._pendingAction] || 0;
      if (this._pendingAction === 5) {
        const prevHeld = (ram[0x0018] & 0xC0) !== 0;
        if (prevHeld && !this._sawHammerReset) {
          bits = 0;
          this._sawHammerReset = true;
        } else if (this._subFrame > 0 && !this._sawHammerReset) {
          bits = 0;
        } else if (this._subFrame > 1) {
          bits = 0;
        }
      }

      this._prevState = ram[0x0300];
      this._subFrame += 1;
      return bits;
    }
  }

  const api = {
    MAX_ROWS,
    MAX_COLS,
    CENTER_COL,
    GRID_CHANNELS,
    SCALAR_DIM,
    NUM_ACTIONS,
    MAX_FRAME_SKIP,
    NES_A,
    NES_B,
    NES_START,
    NES_UP,
    NES_DOWN,
    NES_LEFT,
    NES_RIGHT,
    ACTION_TO_BITS,
    ACTION_NAMES,
    isNesClearTarget,
    isNesBreakable,
    isNesLadder,
    isNesCrumblingLadder,
    isNesHole,
    isNesFallHole,
    VisitTracker,
    encodeNesObservation,
    isNesEpisodeEnded,
    shouldBreakNesStepEarly,
    stepNesActionBatch,
    NesActorGRUNet,
    NesAIController
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.NesBreakerAI = Object.assign(root.NesBreakerAI || {}, api);
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
