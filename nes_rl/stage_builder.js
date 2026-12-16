(function (root) {
  "use strict";

  const path = require("path");
  const { MiniNES } = require(path.join(__dirname, "./mini_nes.js"));
  const AI = require(path.join(__dirname, "./ai_nes_core.js"));

  const ROWS = 8;
  const COLS = 16;

  // 原作 Wrecking Crew の通常タイル番号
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

  // 到達＆クリア可能性チェック（左右端ループ・穴落下・ハシゴ昇降・鉄柱落とし対応）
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

  // 超初級（lvl < 0.15）：基礎ハシゴ昇降 ＋ 壁壊し（敵なし）
  function buildIntroStage(level, rand) {
    const grid = createGrid();
    // 全段を繋ぐ通常ハシゴを2〜3列に配置（下段から始めて段階的に上段へ広げる）
    const minRow = level < 0.05 ? 4 : (level < 0.10 ? 2 : 0);
    const ladCols = [3, 8, 12];
    for (let r = Math.max(1, minRow + 1); r < ROWS; r++) {
      for (const lc of ladCols) {
        if (rand() < 0.78) grid[r][lc] = NES_TILE.LADDER;
      }
      // 最低2本は必ず置く
      grid[r][3] = NES_TILE.LADDER;
      grid[r][11] = NES_TILE.LADDER;
    }

    const startRow = rand() < 0.6 ? 7 : randInt(Math.max(minRow, 4), 7, rand);
    const freeCols = [];
    for (let c = 0; c < COLS; c++) {
      if (grid[startRow][c] === NES_TILE.EMPTY) freeCols.push(c);
    }
    const pCol = pick(freeCols, rand);

    const wallNum = level < 0.06 ? randInt(2, 3, rand) : randInt(3, 5, rand);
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

  // 初〜上級 汎用パズル生成
  function buildBasicStage(level, rand) {
    for (let attempt = 0; attempt < 25; attempt++) {
      const grid = createGrid();

      // 骨格は壊れない通常ハシゴで確保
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
      if (level < 0.32) enemyCnt = rand() < 0.75 ? 1 : 0;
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

  // 鉄柱落とし特化パズル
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

  // あえて落とされる（State 10 被弾落下）ワープ特化パズル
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

  // 通常Phase番号リスト（4の倍数＝ボーナス面を除く 75面）
  const NORMAL_PHASES = [];
  for (let p = 0; p < 100; p++) {
    if ((p + 1) % 4 !== 0) NORMAL_PHASES.push(p);
  }

  class NesStageManager {
    constructor(romBytes, seed = 1) {
      this.nes = new MiniNES(romBytes);
      this.rand = makeRng(seed);
      this.level = 0.0;
      this.snapBeforePhase = null;
      this.snapPlayBase = null;
      this.phaseCache = new Map();
      this._bootBaseSnapshots();
    }

    _bootBaseSnapshots() {
      const nes = this.nes;
      const ram = nes.ram;
      nes.reset();

      // 起動後タイトル表示まで回してから Start を押して 1P ゲームへ入る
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
        throw new Error("ROMのタイトル画面からゲーム開始へ遷移できませんでした");
      }

      // $38 === 2 (マップ準備の直前) をキャプチャ
      for (let f = 0; f < 120; f++) {
        if (ram[0x0037] === 0 && ram[0x0038] === 2) {
          this.snapBeforePhase = nes.saveFastSnapshot();
          break;
        }
        nes.frame(0);
      }
      if (!this.snapBeforePhase) {
        throw new Error("Phaseロード直前ステート ($38==2) の取得に失敗しました");
      }

      // そのまま Phase 1 ($38 === 5) まで進めてカスタム面用のベースを取得
      for (let f = 0; f < 600; f++) {
        if (ram[0x0037] === 0 && ram[0x0038] === 5) {
          this.snapPlayBase = nes.saveFastSnapshot();
          break;
        }
        nes.frame(0);
      }
      if (!this.snapPlayBase) {
        throw new Error("プレイ開始状態 ($38==5) への到達に失敗しました");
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
      for (let f = 0; f < 600; f++) {
        nes.frame(0);
        if (ram[0x0037] === 0 && ram[0x0038] === 5) {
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
      ram[0x005F] = spec.hasFireball ? 1 : 0;
      ram[0x0055] = 0xFF;
      ram[0x0037] = 0;
      ram[0x0038] = 5;
      ram[0x0018] = 0;
      ram[0x001A] = 0;
      ram[0x001C] = 0;

      // マリオ ($0300..$031F)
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

      // 親方 ($0320..$033F)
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

      // ザコ敵 ($0340..$03CF)
      ram.fill(0, 0x0340, 0x03D0);
      for (let off = 0x40; off < 0xD0; off += 0x18) {
        ram[0x0300 + off] = 0x0D; // 未使用スロット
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

      // 火の玉 ($03D0..$03E7)
      ram.fill(0, 0x03D0, 0x03E8);
      ram[0x03D0] = 0x03;
      ram[0x03D6] = 0xFF;
      ram[0x03DD] = 0x80;

      return spec.name;
    }

    setCurriculumLevel(lvl) {
      this.level = Math.max(0.0, Math.min(1.0, Number(lvl) || 0));
    }

    sampleAndLoad() {
      const lvl = this.level;
      const r = this.rand();

      // 1. 超初級：まずはハシゴ＆壁壊しの基礎
      if (lvl < 0.15) {
        return this.loadCustomStage(buildIntroStage(lvl, this.rand));
      }

      // 2. 原作の実ステージ（難易度に応じて序盤Phase〜全75通常Phaseまで解放）
      const realProb = lvl < 0.35 ? 0.18 : (lvl < 0.65 ? 0.35 : 0.45);
      if (r < realProb) {
        let maxIdx = 12;
        if (lvl >= 0.35 && lvl < 0.65) maxIdx = 36;
        else if (lvl >= 0.65) maxIdx = NORMAL_PHASES.length;
        const pIdx = NORMAL_PHASES[Math.floor(this.rand() * Math.min(maxIdx, NORMAL_PHASES.length))];
        return this.loadRealPhase(pIdx);
      }

      // 3. ギミック特化ステージ
      const sp = this.rand();
      if (lvl >= 0.32 && sp < 0.30) {
        if (lvl < 0.50 || this.rand() < 0.55) {
          return this.loadCustomStage(buildPillarStage(lvl, this.rand));
        }
        return this.loadCustomStage(buildKnockdownWarpStage(lvl, this.rand));
      }

      // 4. 汎用ランダムパズル
      return this.loadCustomStage(buildBasicStage(lvl, this.rand));
    }
  }

  module.exports = {
    NES_TILE,
    NORMAL_PHASES,
    NesStageManager
  };
})(typeof globalThis !== "undefined" ? globalThis : window);
