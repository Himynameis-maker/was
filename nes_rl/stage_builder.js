(function (root) {
  "use strict";

  const path = require("path");
  const { MiniNES } = require(path.join(__dirname, "./mini_nes.js"));
  const AI = require(path.join(__dirname, "./ai_nes_core.js"));

  const ROWS = 8;
  const COLS = 16;

  const NES_TILE = {
    EMPTY: 0x00,
    LADDER: 0x01,
    DRUM: 0x08,
    HOLE: 0x09,
    WALL_2: 0x92,
    WALL_3: 0xA3,
    BOMB: 0xB1,
    WALL_1: 0xC1,
    BREAK_LADDER: 0xD1,
    DOOR: 0xE1,
    PILLAR: 0xF1
  };

  function makeRng(seed) {
    let s = (seed >>> 0) || 987654321;
    return function rand() {
      s ^= s << 13;
      s >>>= 0;
      s ^= s >>> 17;
      s ^= s << 5;
      s >>>= 0;
      return (s >>> 0) / 4294967296;
    };
  }

  function clamp01(x) {
    return x < 0 ? 0 : (x > 1 ? 1 : x);
  }

  function randInt(min, max, rand) {
    return min + Math.floor(rand() * (max - min + 1));
  }

  function pick(arr, rand) {
    return arr[Math.floor(rand() * arr.length)];
  }

  function shuffle(arr, rand) {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    return arr;
  }

  function createGrid() {
    const g = [];
    for (let r = 0; r < ROWS; r++) g.push(new Uint8Array(COLS));
    return g;
  }

  function isClearableGrid(grid, startRow, startCol) {
    const visited = new Set();
    const keyOf = (r, c) => (r << 4) | (c & 0x0F);
    const queue = [[startRow, startCol]];
    visited.add(keyOf(startRow, startCol));

    const canStand = (r, c) => {
      const t = grid[r][c];
      if (t === NES_TILE.DRUM) return false;
      if (r === ROWS - 1) return true;
      const b = grid[r + 1][c];
      if (AI.isNesHole(t)) return false;
      if (t === NES_TILE.LADDER && b === NES_TILE.LADDER) return false;
      if (t === NES_TILE.BREAK_LADDER && b === NES_TILE.BREAK_LADDER) return false;
      return true;
    };

    while (queue.length > 0) {
      const [r, c] = queue.shift();
      const t = grid[r][c];
      const below = r < ROWS - 1 ? grid[r + 1][c] : NES_TILE.EMPTY;

      if (canStand(r, c) || AI.isNesLadder(t)) {
        for (const dc of [-1, 1]) {
          const nc = (c + dc) & 0x0F;
          const nt = grid[r][nc];
          if (nt === NES_TILE.DRUM) continue;
          const nk = keyOf(r, nc);
          if (!visited.has(nk)) {
            if (canStand(r, nc) ||
                (r < ROWS - 1 && AI.isNesLadder(nt) && grid[r + 1][nc] === nt) ||
                AI.isNesHole(nt)) {
              visited.add(nk);
              queue.push([r, nc]);
            }
          }
        }
      }

      if (r < ROWS - 1 && AI.isNesHole(t) && below !== NES_TILE.DRUM) {
        const dk = keyOf(r + 1, c);
        if (!visited.has(dk)) { visited.add(dk); queue.push([r + 1, c]); }
      }
      if (r > 0 && AI.isNesLadder(t) && grid[r - 1][c] !== NES_TILE.DRUM) {
        const uk = keyOf(r - 1, c);
        if (!visited.has(uk)) { visited.add(uk); queue.push([r - 1, c]); }
      }
      if (r < ROWS - 1 && AI.isNesLadder(below) && below !== NES_TILE.DRUM) {
        const dk = keyOf(r + 1, c);
        if (!visited.has(dk)) { visited.add(dk); queue.push([r + 1, c]); }
      }
    }

    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const t = grid[r][c];
        if (!AI.isNesClearTarget(t)) continue;
        if (t === NES_TILE.BREAK_LADDER) {
          let br = r;
          while (br < ROWS - 1 && grid[br + 1][c] === NES_TILE.BREAK_LADDER) br += 1;
          if (!visited.has(keyOf(br, c)) && !visited.has(keyOf(r, c))) return false;
        } else {
          const directOk = visited.has(keyOf(r, c));
          const pillarBelowOk = r < ROWS - 1 && grid[r + 1][c] === NES_TILE.PILLAR && visited.has(keyOf(r + 1, c));
          if (!directOk && !pillarBelowOk) return false;
        }
      }
    }
    return true;
  }

  function addRandomEnemies(grid, pRow, pCol, count, rand, includeBack = true) {
    const spots = [];
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        if (r === pRow && Math.abs(c - pCol) <= 3) continue;
        const t = grid[r][c];
        if (t === NES_TILE.DRUM || AI.isNesHole(t) || t === NES_TILE.DOOR) continue;
        if (r < ROWS - 1 && AI.isNesLadder(t) && grid[r + 1][c] === t) continue;
        spots.push({ r, c });
      }
    }
    shuffle(spots, rand);
    const specs = [
      { speedMask: 0x25, isCrawler: false },
      { speedMask: 0x55, isCrawler: false },
      { speedMask: 0x77, isCrawler: true }
    ];
    const out = [];
    for (let i = 0; i < count && spots.length > 0 && out.length < 6; i++) {
      const sp = spots.pop();
      const spec = pick(specs, rand);
      out.push({
        row: sp.r,
        col: sp.c,
        speedMask: spec.speedMask,
        isCrawler: spec.isCrawler,
        isBack: includeBack && rand() < 0.3,
        dir: rand() < 0.5 ? 2 : 1
      });
    }
    return out;
  }

  function buildIntroStage(level, rand) {
    const grid = createGrid();
    const minRow = level < 0.06 ? 6 : (level < 0.11 ? 3 : 0);
    const ladCols = [3, 8, 12];
    for (let r = Math.max(1, minRow + 1); r < ROWS; r++) {
      for (const lc of ladCols) {
        if (rand() < 0.78) grid[r][lc] = NES_TILE.LADDER;
      }
      grid[r][3] = NES_TILE.LADDER;
      grid[r][11] = NES_TILE.LADDER;
    }

    const startRow = rand() < 0.65 ? 7 : randInt(minRow, 7, rand);
    const freeCols = [];
    for (let c = 0; c < COLS; c++) {
      if (grid[startRow][c] === NES_TILE.EMPTY) freeCols.push(c);
    }
    const pCol = pick(freeCols, rand);

    const wallNum = level < 0.06 ? 2 : randInt(3, 5, rand);
    const cand = [];
    for (let r = minRow; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        if (grid[r][c] === NES_TILE.EMPTY && !(r === startRow && c === pCol)) {
          cand.push([r, c]);
        }
      }
    }
    shuffle(cand, rand);
    for (let i = 0; i < wallNum && i < cand.length; i++) {
      grid[cand[i][0]][cand[i][1]] = NES_TILE.WALL_1;
    }

    return {
      name: "nes:intro",
      grid,
      player: { row: startRow, col: pCol, dir: rand() < 0.5 ? 2 : 1 },
      hunter: null,
      enemies: [],
      hasFireball: false
    };
  }

  function buildBasicStage(level, rand) {
    for (let attempt = 0; attempt < 25; attempt++) {
      const grid = createGrid();

      for (let r = 1; r < ROWS; r++) {
        const pool = [];
        for (let c = 0; c < COLS; c++) pool.push(c);
        shuffle(pool, rand);
        const chosen = [];
        const cnt = randInt(2, 3, rand);
        for (const c of pool) {
          if (chosen.some(pc => Math.abs(pc - c) <= 1)) continue;
          grid[r][c] = NES_TILE.LADDER;
          chosen.push(c);
          if (chosen.length >= cnt) break;
        }
      }

      const startRow = rand() < 0.7 ? 7 : randInt(2, 7, rand);
      const freeStart = [];
      for (let c = 0; c < COLS; c++) {
        if (grid[startRow][c] === NES_TILE.EMPTY) freeStart.push(c);
      }
      if (freeStart.length === 0) continue;
      const pCol = pick(freeStart, rand);

      const freeAll = [];
      for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) {
          if (grid[r][c] === NES_TILE.EMPTY && !(r === startRow && c === pCol)) {
            freeAll.push([r, c]);
          }
        }
      }
      shuffle(freeAll, rand);

      const targetNum = level < 0.35 ? randInt(3, 6, rand) : (level < 0.65 ? randInt(5, 10, rand) : randInt(7, 13, rand));
      const wallBag = level < 0.35
        ? [NES_TILE.WALL_1, NES_TILE.WALL_1, NES_TILE.WALL_2]
        : (level < 0.65 ? [NES_TILE.WALL_1, NES_TILE.WALL_2] : [NES_TILE.WALL_1, NES_TILE.WALL_2, NES_TILE.WALL_3]);

      let idx = 0;
      for (let i = 0; i < targetNum && idx < freeAll.length; i++, idx++) {
        const [r, c] = freeAll[idx];
        if (level >= 0.25 && r >= 1 && rand() < 0.18 && grid[r - 1][c] === NES_TILE.EMPTY) {
          grid[r][c] = NES_TILE.BREAK_LADDER;
        } else {
          grid[r][c] = pick(wallBag, rand);
        }
      }

      const drumCnt = randInt(1, level < 0.4 ? 2 : 4, rand);
      const holeCnt = randInt(0, level < 0.4 ? 1 : 3, rand);
      const bombCnt = randInt(1, 3, rand);
      const doorCnt = level < 0.35 ? 0 : randInt(0, 2, rand);

      for (let i = 0; i < drumCnt && idx < freeAll.length; i++, idx++) {
        const [r, c] = freeAll[idx];
        if (r < ROWS - 1 && AI.isNesLadder(grid[r + 1][c])) continue;
        grid[r][c] = NES_TILE.DRUM;
      }
      for (let i = 0; i < holeCnt && idx < freeAll.length; i++, idx++) {
        const [r, c] = freeAll[idx];
        if (r >= ROWS - 1 || AI.isNesLadder(grid[r + 1][c])) continue;
        grid[r][c] = NES_TILE.HOLE;
      }
      for (let i = 0; i < bombCnt && idx < freeAll.length; i++, idx++) {
        const [r, c] = freeAll[idx];
        grid[r][c] = NES_TILE.BOMB;
      }
      for (let i = 0; i < doorCnt && idx < freeAll.length; i++, idx++) {
        const [r, c] = freeAll[idx];
        grid[r][c] = NES_TILE.DOOR;
      }

      if (!isClearableGrid(grid, startRow, pCol)) continue;

      let enemyCnt = 0;
      // 敵の初登場を段階的に (0.10: 25% → 0.32: 75%)。以前は一気に 75% だった
      if (level < 0.32) enemyCnt = rand() < (0.25 + 0.5 * clamp01((level - 0.10) / 0.22)) ? 1 : 0;
      else if (level < 0.65) enemyCnt = randInt(1, 3, rand);
      else enemyCnt = randInt(2, 4, rand);

      let hunter = null;
      if (level >= 0.4 && rand() < 0.35) {
        const hr = randInt(0, 7, rand);
        const hc = randInt(0, 15, rand);
        if (!(hr === startRow && hc === pCol) && grid[hr][hc] !== NES_TILE.DRUM) {
          hunter = { row: hr, col: hc, dir: rand() < 0.5 ? 2 : 1 };
        }
      }

      return {
        name: "nes:basic",
        grid,
        player: { row: startRow, col: pCol, dir: rand() < 0.5 ? 2 : 1 },
        hunter,
        enemies: addRandomEnemies(grid, startRow, pCol, enemyCnt, rand, level >= 0.45),
        hasFireball: level >= 0.55 && rand() < 0.35
      };
    }
    return buildIntroStage(level, rand);
  }

  function buildPillarStage(level, rand) {
    const grid = createGrid();
    const cols = [];
    for (let c = 1; c < COLS - 1; c++) cols.push(c);
    shuffle(cols, rand);

    const ladCol = cols.pop();
    for (let r = 2; r < ROWS; r++) grid[r][ladCol] = NES_TILE.LADDER;

    const baseRow = randInt(3, 7, rand);
    for (let i = 0; i < 3 && cols.length > 0; i++) {
      const c = cols.pop();
      const r = Math.max(1, Math.min(7, baseRow - (i % 2)));
      grid[r][c] = NES_TILE.PILLAR;
      const above = pick([NES_TILE.WALL_1, NES_TILE.WALL_2, NES_TILE.BOMB, NES_TILE.DRUM], rand);
      grid[r - 1][c] = above;
      if (above === NES_TILE.DRUM && c + 1 < COLS && grid[r][c + 1] === NES_TILE.EMPTY) {
        grid[r][c + 1] = NES_TILE.WALL_1;
      }
    }

    const gCol = cols.pop() || 2;
    grid[7][gCol] = NES_TILE.PILLAR;
    grid[6][gCol] = level > 0.5 ? NES_TILE.WALL_2 : NES_TILE.WALL_1;

    let pCol = 0;
    while (pCol < COLS && grid[7][pCol] !== NES_TILE.EMPTY) pCol++;
    if (pCol >= COLS) pCol = 0;

    return {
      name: "nes:pillar",
      grid,
      player: { row: 7, col: pCol, dir: 1 },
      hunter: null,
      enemies: level > 0.5 ? addRandomEnemies(grid, 7, pCol, randInt(1, 2, rand), rand, false) : [],
      hasFireball: false
    };
  }

  function buildKnockdownWarpStage(level, rand) {
    const grid = createGrid();
    const startRow = randInt(1, 3, rand);
    const bombCol = randInt(4, 11, rand);
    grid[startRow][1] = NES_TILE.DRUM;
    grid[startRow][14] = NES_TILE.DRUM;
    grid[startRow][bombCol] = NES_TILE.BOMB;

    const side = rand() < 0.5 ? -1 : 1;
    const pCol = bombCol - side;
    grid[startRow][bombCol + side] = NES_TILE.WALL_1;

    const bottomCount = randInt(1, 3, rand);
    for (let i = 0; i < bottomCount; i++) {
      const bc = 3 + i * 3;
      grid[7][bc] = level > 0.65 ? NES_TILE.WALL_2 : NES_TILE.WALL_1;
    }

    return {
      name: "nes:knockdown_warp",
      grid,
      player: { row: startRow, col: pCol, dir: side > 0 ? 1 : 2 },
      hunter: level > 0.65 && rand() < 0.35 ? { row: 7, col: 2, dir: 1 } : null,
      enemies: level > 0.65 ? addRandomEnemies(grid, startRow, pCol, 1, rand, false) : [],
      hasFireball: false
    };
  }

  const NORMAL_PHASES = [];
  for (let p = 0; p < 100; p++) {
    if ((p + 1) % 4 !== 0) NORMAL_PHASES.push(p);
  }

  class NesStageManager {
    constructor(romBytes, seed = 1) {
      this.nes = new MiniNES(romBytes);
      this.rand = makeRng(seed);
      this.level = 0.0;
      this.realScale = 0.0;   // 原作ステージの規模 0=壁3個だけ残す … 1=全部
      this.snapBeforePhase = null;
      this.snapPlayBase = null;
      this.phaseCache = new Map();
      this._bootBaseSnapshots();
    }

    _bootBaseSnapshots() {
      const nes = this.nes;
      const ram = nes.ram;
      nes.reset();

      for (let f = 0; f < 60; f++) nes.frame(0);

      let started = false;
      for (let attempt = 0; attempt < 15 && !started; attempt++) {
        for (let f = 0; f < 4; f++) {
          nes.frame(AI.NES_START);
          if (ram[0x0037] === 0) { started = true; break; }
        }
        for (let f = 0; f < 16 && !started; f++) {
          nes.frame(0);
          if (ram[0x0037] === 0) { started = true; break; }
        }
      }
      if (!started) {
        throw new Error("ROMのタイトル画面からゲーム開始へ遷移できませんでした ($37=" + ram[0x0037] + ")");
      }

      for (let f = 0; f < 240; f++) {
        if (ram[0x0037] === 0 && ram[0x0038] === 2) {
          this.snapBeforePhase = nes.saveFastSnapshot();
          break;
        }
        nes.frame(0);
      }
      if (!this.snapBeforePhase) {
        throw new Error("Phaseロード直前ステート ($38==2) の取得に失敗しました ($38=" + ram[0x0038] + ")");
      }

      for (let f = 0; f < 1800; f++) {
        if (ram[0x0037] === 0 && ram[0x0038] === 4 && ram[0x0042] === 3) {
          this.snapPlayBase = nes.saveFastSnapshot();
          break;
        }
        nes.frame(0);
      }
      if (!this.snapPlayBase) {
        throw new Error("プレイ開始状態 ($38==4, $42==3) への到達に失敗しました ($37=" + ram[0x0037] + ", $38=" + ram[0x0038] + ", $42=" + ram[0x0042] + ")");
      }
    }

    loadRealPhase(phaseIdx) {
      const nes = this.nes;
      const ram = nes.ram;
      const cached = this.phaseCache.get(phaseIdx);
      if (cached) {
        nes.loadFastSnapshot(cached);
        return "phase:" + (phaseIdx + 1);
      }

      nes.loadFastSnapshot(this.snapBeforePhase);
      ram[0x0092] = phaseIdx & 0xFF;
      let ok = false;
      for (let f = 0; f < 1800; f++) {
        nes.frame(0);
        if (ram[0x0037] === 0 && ram[0x0038] === 4 && ram[0x0042] === 3) {
          ok = true;
          break;
        }
      }
      if (!ok) {
        nes.loadFastSnapshot(this.snapPlayBase);
        return "phase:fallback_1";
      }
      this.phaseCache.set(phaseIdx, nes.saveFastSnapshot());
      return "phase:" + (phaseIdx + 1);
    }

    loadCustomStage(spec) {
      const nes = this.nes;
      const ram = nes.ram;
      nes.loadFastSnapshot(this.snapPlayBase);

      ram.fill(0, 0x0500, 0x0600);
      ram.fill(0, 0x0400, 0x0500);

      let doorSlot = 0;
      for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) {
          const t = spec.grid[r][c];
          const cr = (r << 4) | c;
          ram[0x0500 + cr] = t;
          if (t === NES_TILE.DOOR && doorSlot < 8) {
            const base = 0x04B0 + doorSlot * 4;
            ram[base] = 1;
            ram[base + 1] = 0;
            ram[base + 2] = cr;
            ram[base + 3] = 0;
            doorSlot += 1;
          }
        }
      }

      ram[0x004C] = 0;
      ram[0x005C] = 0;
      ram[0x005F] = spec.hasFireball ? 0 : 1; // $5F === 0 が出現、非0が無効
      ram[0x0055] = 0xFF;
      ram[0x0037] = 0;
      ram[0x0038] = 4;
      ram[0x0042] = 3;
      ram[0x0018] = 0;
      ram[0x001A] = 0;
      ram[0x001C] = 0;

      ram.fill(0, 0x0300, 0x0320);
      const p = spec.player;
      const py = (p.row + 1) * 32;
      ram[0x0300] = 0;
      ram[0x0308] = p.dir || 1;
      ram[0x0309] = (p.col * 16) & 0xFF;
      ram[0x030F] = ((p.row << 4) | p.col) & 0xFF;
      ram[0x0315] = py & 0xFF;
      ram[0x0316] = (py >> 8) & 0xFF;
      ram[0x0313] = ram[0x0315];
      ram[0x0314] = ram[0x0316];

      ram.fill(0, 0x0320, 0x0340);
      if (spec.hunter) {
        const h = spec.hunter;
        const hy = (h.row + 1) * 32;
        ram[0x0320] = 0;
        ram[0x0328] = h.dir || 2;
        ram[0x0329] = (h.col * 16) & 0xFF;
        ram[0x032F] = ((h.row << 4) | h.col) & 0xFF;
        ram[0x0335] = hy & 0xFF;
        ram[0x0336] = (hy >> 8) & 0xFF;
        ram[0x0333] = ram[0x0335];
        ram[0x0334] = ram[0x0336];
      } else {
        ram[0x0320] = 0xFF;
      }

      ram.fill(0, 0x0340, 0x03D0);
      for (let off = 0x40; off < 0xD0; off += 0x18) {
        ram[0x0300 + off] = 0x0D;
      }
      const enemies = spec.enemies || [];
      ram[0x0053] = 0x40 + Math.min(6, enemies.length) * 0x18;
      for (let i = 0; i < enemies.length && i < 6; i++) {
        const e = enemies[i];
        const off = 0x40 + i * 0x18;
        const ey = (e.row + 1) * 32;
        ram[0x0300 + off] = 0;
        ram[0x0304 + off] = e.speedMask;
        ram[0x0308 + off] = (e.isBack ? 1 : 0) | (e.isCrawler ? 2 : 0);
        ram[0x0309 + off] = (e.col * 16) & 0xFF;
        ram[0x030F + off] = ((e.row << 4) | e.col) & 0xFF;
        ram[0x0312 + off] = (e.dir || 2) | (e.isCrawler ? 0x08 : 0x00);
        ram[0x0315 + off] = ey & 0xFF;
        ram[0x0316 + off] = (ey >> 8) & 0xFF;
        ram[0x0313 + off] = ram[0x0315 + off];
        ram[0x0314 + off] = ram[0x0316 + off];
      }

      ram.fill(0, 0x03D0, 0x03E8);
      ram[0x03D0] = 0x03;
      ram[0x03D6] = 0xFF;
      ram[0x03DD] = 0x80;

      return spec.name;
    }

    setRealScale(x) {
      this.realScale = Math.max(0.0, Math.min(1.0, Number(x) || 0));
    }

    // 原作ステージの壁(クリア対象)をランダムに間引き、残す数を realScale で調整する。
    // 本物の配置(梯子・穴・敵)のまま「規模」だけを段階的に上げるための橋渡し。
    thinRealTargets(rs) {
      if (rs >= 0.999) return;
      const ram = this.nes.ram;

      // 敵も間引く。原作の敵は自分から襲ってくる(先頭12ステージは平均2.7体で、
      // 放置するだけで半数のステージでやられる)ため、敵の数も realScale で段階的に増やす。
      // 期待値は 元の敵数 × rs (確率的な丸め)。rs=0 は敵なし。
      const end = ram[0x53];
      if (end > 0x40 && end <= 0xD0) {
        const slots = Math.floor((end - 0x40) / 0x18);
        let keepE = Math.floor(slots * rs);
        if (this.rand() < slots * rs - keepE) keepE += 1;
        keepE = Math.min(slots, keepE);
        if (keepE < slots) {
          for (let k = keepE; k < slots; k++) ram[0x0300 + 0x40 + k * 0x18] = 0xFF;
          ram[0x53] = 0x40 + keepE * 0x18;
        }
      }

      const idx = [];
      for (let c = 0; c < 128; c++) {
        if (AI.isNesClearTarget(ram[0x0500 + c])) idx.push(c);
      }
      const n = idx.length;
      const keep = Math.min(n, Math.ceil(3 + (n - 3) * rs));
      if (keep >= n) return;
      for (let i = n - 1; i > 0; i--) {
        const j = Math.floor(this.rand() * (i + 1));
        const tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
      }
      for (let i = keep; i < n; i++) ram[0x0500 + idx[i]] = 0;
    }

    setCurriculumLevel(lvl) {
      this.level = Math.max(0.0, Math.min(1.0, Number(lvl) || 0));
    }

    sampleAndLoad() {
      // --- 難易度の崖をなくすための設計 -------------------------------------
      // (1) 毎エピソードの「実効難易度」を現在値の少し下〜現在値で揺らす。
      //     builder 内の各閾値(0.15/0.25/0.32/0.35/0.4/0.45/0.55/0.65)が
      //     curriculum の +0.01 刻みでなだらかな混合比の変化になる。
      // (2) 20% は 0〜現在値 の一様で復習出題 (早い段階から忘却を防ぐ)。
      const L = this.level;
      let lvl;
      if (L >= 0.05 && this.rand() < 0.20) {
        lvl = this.rand() * L;
      } else {
        lvl = Math.max(0, L - this.rand() * 0.10);
      }

      // intro(敵なし) → basic(敵あり) を 0.10〜0.20 でなだらかに移行
      const pBasic = clamp01((lvl - 0.10) / 0.10);
      if (this.rand() >= pBasic) {
        return this.loadCustomStage(buildIntroStage(lvl, this.rand));
      }

      // 原作の実ステージ(壁 9〜44個・敵 1〜6体)は 0.30 から少しずつ混ぜる
      const realProb = clamp01((lvl - 0.30) / 0.45) * 0.45;
      if (this.rand() < realProb) {
        const total = NORMAL_PHASES.length;
        // 出題するステージの幅と壁の数は、curriculum ではなく realScale(学習側が
        // 原作ステージのクリア率を見て上げる)で決める。
        const rs = clamp01(this.realScale);
        const maxIdx = Math.min(total, 12 + Math.floor((total - 12) * rs));
        const pIdx = NORMAL_PHASES[Math.floor(this.rand() * maxIdx)];
        const name = this.loadRealPhase(pIdx);
        this.thinRealTargets(rs);
        return name;
      }

      const sp = this.rand();
      if (lvl >= 0.32 && sp < 0.30) {
        if (lvl < 0.50 || this.rand() < 0.55) {
          return this.loadCustomStage(buildPillarStage(lvl, this.rand));
        }
        return this.loadCustomStage(buildKnockdownWarpStage(lvl, this.rand));
      }

      return this.loadCustomStage(buildBasicStage(lvl, this.rand));
    }
  }

  module.exports = {
    NES_TILE,
    NORMAL_PHASES,
    NesStageManager
  };
})(typeof globalThis !== "undefined" ? globalThis : window);
