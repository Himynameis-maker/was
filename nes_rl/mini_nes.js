(function (root) {
  "use strict";

  const MIRS = [
    [0, 0, 1024, 1024],
    [0, 1024, 0, 1024],
    [0, 0, 0, 0],
    [1024, 1024, 1024, 1024],
    [0, 1024, 2048, 3072]
  ];

  class MiniNES {
    constructor(romBytes) {
      this.ram = new Uint8Array(2048);
      this.nt = new Uint8Array(4096);
      this.oam = new Uint8Array(256);
      this.pal = new Uint8Array(32);
      this.sram = new Uint8Array(8192);

      this.pb = [0, 0, 0, 0];
      this.cb = [0, 0, 0, 0, 0, 0, 0, 0];
      this.mr = new Array(16).fill(0);
      this.ntmap = MIRS[0];

      this.bg = new Uint8Array(256);
      this.sb = new Uint8Array(256);

      this.A = 0; this.X = 0; this.Y = 0; this.S = 0xFD; this.P = 0x24; this.pc = 0;
      this.cyc = 0; this.tgt = 0; this.nmi = 0; this.irq = 0; this.cx = 0;
      this.ctrl = 0; this.mask = 0; this.st = 0; this.v = 0; this.t = 0; this.fx = 0;
      this.w = 0; this.oa = 0; this.buf = 0; this.pidx = 0; this.strobe = 0;
      this.inputBits = 0;
      this.fastPpu = true;

      this.loadRom(romBytes);
    }

    loadRom(romBytes) {
      const h = new Uint8Array(romBytes);
      if (h[0] !== 78 || h[1] !== 69 || h[2] !== 83 || h[3] !== 26) {
        throw new Error("iNES (.nes) ファイルではありません");
      }
      const m = (h[6] >> 4) | (h[7] & 0xF0);
      if (![0, 1, 2, 3, 4, 7].includes(m)) {
        throw new Error("未対応マッパー: " + m);
      }
      const o = 16 + (h[6] & 4 ? 512 : 0);
      this.prg = h.slice(o, o + h[4] * 16384);
      const chrOff = o + h[4] * 16384;
      this.chrRam = !h[5];
      this.chr = this.chrRam ? new Uint8Array(8192) : h.slice(chrOff, chrOff + h[5] * 8192);
      this.map = m;
      this.np8 = h[4] * 2;
      this.nc1 = this.chr.length >> 10;
      this.four = (h[6] & 8) ? 1 : 0;
      this.mir0 = h[6] & 1;
      this.mir = this.mir0;
      this.reset();
    }

    sp8(i, b) { this.pb[i] = (b % this.np8) * 8192; }
    sc1(i, b) { this.cb[i] = (b % this.nc1) * 1024; }

    mu() {
      const l = this.np8 - 1;
      const mr = this.mr;
      let i;
      if (this.map === 1) {
        const c = mr[1], m = (c >> 2) & 3, p = mr[4] & 15;
        if (m < 2) for (i = 0; i < 4; i++) this.sp8(i, (p & 14) * 2 + i);
        else if (m === 2) { this.sp8(0, 0); this.sp8(1, 1); this.sp8(2, p * 2); this.sp8(3, p * 2 + 1); }
        else { this.sp8(0, p * 2); this.sp8(1, p * 2 + 1); this.sp8(2, l - 1); this.sp8(3, l); }
        for (i = 0; i < 8; i++) this.sc1(i, (c & 16) ? (i < 4 ? mr[2] * 4 + i : mr[3] * 4 + i - 4) : (mr[2] & 30) * 4 + i);
        this.mir = [2, 3, 1, 0][c & 3];
      } else if (this.map === 4) {
        const c = mr[0], R = mr.slice(1, 9), f = (c >> 6) & 1;
        this.sp8(f ? 2 : 0, R[6]); this.sp8(1, R[7]); this.sp8(f ? 0 : 2, l - 1); this.sp8(3, l);
        const b = [R[0] & 254, R[0] | 1, R[1] & 254, R[1] | 1, R[2], R[3], R[4], R[5]];
        for (i = 0; i < 8; i++) this.sc1(i, (c & 128) ? b[(i + 4) & 7] : b[i]);
        this.mir = (mr[9] & 1) ? 0 : 1;
      } else if (this.map === 2) {
        const b = mr[0] * 2;
        this.sp8(0, b); this.sp8(1, b + 1); this.sp8(2, l - 1); this.sp8(3, l);
        for (i = 0; i < 8; i++) this.sc1(i, i);
        this.mir = this.mir0;
      } else if (this.map === 3) {
        for (i = 0; i < 4; i++) this.sp8(i, i);
        for (i = 0; i < 8; i++) this.sc1(i, mr[0] * 8 + i);
        this.mir = this.mir0;
      } else if (this.map === 7) {
        for (i = 0; i < 4; i++) this.sp8(i, (mr[0] & 7) * 4 + i);
        for (i = 0; i < 8; i++) this.sc1(i, i);
        this.mir = 2 + ((mr[0] >> 4) & 1);
      } else {
        for (i = 0; i < 4; i++) this.sp8(i, i);
        for (i = 0; i < 8; i++) this.sc1(i, i);
        this.mir = this.mir0;
      }
      this.ntmap = MIRS[this.four ? 4 : this.mir];
    }

    mw(a, d) {
      const mr = this.mr;
      if (this.map === 1) {
        if (d & 128) { mr[0] = 16; mr[1] |= 12; }
        else {
          const f = mr[0] & 1;
          mr[0] = (mr[0] >> 1) | ((d & 1) << 4);
          if (f) { mr[1 + ((a >> 13) & 3)] = mr[0]; mr[0] = 16; }
        }
      } else if (this.map === 4) {
        const e = a & 1;
        switch ((a >> 13) & 3) {
          case 0: if (e) mr[1 + (mr[0] & 7)] = d; else mr[0] = d; break;
          case 1: if (!e) mr[9] = d; break;
          case 2: if (e) { mr[11] = 0; mr[12] = 1; } else mr[10] = d; break;
          case 3: if (e) mr[13] = 1; else { mr[13] = 0; this.irq = 0; } break;
        }
      } else {
        mr[0] = d;
      }
      this.mu();
    }

    m3() {
      const mr = this.mr;
      if (mr[11] === 0 || mr[12]) { mr[11] = mr[10]; mr[12] = 0; }
      else mr[11]--;
      if (mr[11] === 0 && mr[13]) this.irq = 1;
    }

    pa(a) { a &= 31; return (a & 3) ? a : (a & 15); }
    pv(a) {
      return a < 0x2000
        ? this.chr[this.cb[a >> 10] + (a & 0x3FF)]
        : this.nt[this.ntmap[(a >> 10) & 3] + (a & 0x3FF)];
    }

    pr(r) {
      if (r === 2) { const s = this.st; this.st &= 0x7F; this.w = 0; return s; }
      if (r === 4) return this.oam[this.oa];
      if (r === 7) {
        const a = this.v & 0x3FFF;
        let o;
        if (a >= 0x3F00) {
          o = this.pal[this.pa(a)];
          this.buf = this.nt[this.ntmap[(a >> 10) & 3] + (a & 0x3FF)];
        } else {
          o = this.buf;
          this.buf = this.pv(a);
        }
        this.v = (this.v + ((this.ctrl & 4) ? 32 : 1)) & 0x7FFF;
        return o;
      }
      return 0;
    }

    pw(r, d) {
      if (r === 0) {
        const o = this.ctrl;
        this.ctrl = d;
        this.t = (this.t & 0x73FF) | ((d & 3) << 10);
        if ((d & 128) && !(o & 128) && (this.st & 128)) this.nmi = 1;
      } else if (r === 1) this.mask = d;
      else if (r === 3) this.oa = d;
      else if (r === 4) { this.oam[this.oa] = d; this.oa = (this.oa + 1) & 255; }
      else if (r === 5) {
        if (!this.w) { this.fx = d & 7; this.t = (this.t & 0x7FE0) | (d >> 3); }
        else this.t = (this.t & 0x0C1F) | ((d & 7) << 12) | ((d & 0xF8) << 2);
        this.w ^= 1;
      } else if (r === 6) {
        if (!this.w) this.t = (this.t & 0xFF) | ((d & 0x3F) << 8);
        else { this.t = (this.t & 0x7F00) | d; this.v = this.t; }
        this.w ^= 1;
      } else if (r === 7) {
        const a = this.v & 0x3FFF;
        if (a < 0x2000) { if (this.chrRam) this.chr[this.cb[a >> 10] + (a & 0x3FF)] = d; }
        else if (a < 0x3F00) this.nt[this.ntmap[(a >> 10) & 3] + (a & 0x3FF)] = d;
        else this.pal[this.pa(a)] = d & 63;
        this.v = (this.v + ((this.ctrl & 4) ? 32 : 1)) & 0x7FFF;
      }
    }

    rd(a) {
      if (a < 0x2000) return this.ram[a & 0x7FF];
      if (a >= 0x8000) return this.prg[this.pb[(a >> 13) & 3] + (a & 0x1FFF)];
      if (a < 0x4000) return this.pr(a & 7);
      if (a >= 0x6000) return this.sram[a & 0x1FFF];
      if (a === 0x4016) {
        const r = this.pidx < 8 ? ((this.inputBits >> this.pidx) & 1) : 1;
        if (!this.strobe) this.pidx++;
        return r | 0x40;
      }
      return 0;
    }

    wr(a, d) {
      if (a < 0x2000) { this.ram[a & 0x7FF] = d; return; }
      if (a < 0x4000) { this.pw(a & 7, d); return; }
      if (a >= 0x8000) { this.mw(a, d); return; }
      if (a >= 0x6000) { this.sram[a & 0x1FFF] = d; return; }
      if (a === 0x4014) {
        const b = d << 8;
        for (let i = 0; i < 256; i++) this.oam[(this.oa + i) & 255] = this.rd(b + i);
        this.cyc += 513;
        return;
      }
      if (a === 0x4016) { this.strobe = d & 1; if (this.strobe) this.pidx = 0; }
    }

    push(d) { this.ram[0x100 | this.S] = d; this.S = (this.S - 1) & 255; }
    pop() { this.S = (this.S + 1) & 255; return this.ram[0x100 | this.S]; }
    zn(d) { this.P = (this.P & 0x7D) | (d & 0x80) | (d ? 0 : 2); }
    adc(d) {
      const s = this.A + d + (this.P & 1);
      this.P = (this.P & ~0x41) | (s > 255 ? 1 : 0) | (((this.A ^ s) & (d ^ s) & 0x80) ? 0x40 : 0);
      this.A = s & 255;
      this.zn(this.A);
    }
    cmp(r, d) { this.P = (this.P & ~1) | (r >= d ? 1 : 0); this.zn((r - d) & 255); }
    sh(a, d) {
      const c = this.P & 1;
      let r;
      switch (a) {
        case 0: this.P = (this.P & ~1) | (d >> 7); r = (d << 1) & 255; break;
        case 1: this.P = (this.P & ~1) | (d >> 7); r = ((d << 1) | c) & 255; break;
        case 2: this.P = (this.P & ~1) | (d & 1); r = d >> 1; break;
        case 3: this.P = (this.P & ~1) | (d & 1); r = (d >> 1) | (c << 7); break;
        case 6: r = (d - 1) & 255; break;
        default: r = (d + 1) & 255;
      }
      this.zn(r);
      return r;
    }

    am(m) {
      switch (m) {
        case 0: { const z = (this.rd(this.pc++) + this.X) & 255; return this.rd(z) | (this.rd((z + 1) & 255) << 8); }
        case 1: return this.rd(this.pc++);
        case 2: return this.pc++;
        case 3: { const a = this.rd(this.pc) | (this.rd(this.pc + 1) << 8); this.pc += 2; return a; }
        case 4: { const z = this.rd(this.pc++), a = this.rd(z) | (this.rd((z + 1) & 255) << 8), r = (a + this.Y) & 0xFFFF; if ((a ^ r) & 0xFF00) this.cx = 1; return r; }
        case 5: return (this.rd(this.pc++) + this.X) & 255;
        case 6: { const a = this.rd(this.pc) | (this.rd(this.pc + 1) << 8); this.pc += 2; const r = (a + this.Y) & 0xFFFF; if ((a ^ r) & 0xFF00) this.cx = 1; return r; }
        case 7: { const a = this.rd(this.pc) | (this.rd(this.pc + 1) << 8); this.pc += 2; const r = (a + this.X) & 0xFFFF; if ((a ^ r) & 0xFF00) this.cx = 1; return r; }
        default: return (this.rd(this.pc++) + this.Y) & 255;
      }
    }

    stepCpu() {
      if (this.nmi) {
        this.nmi = 0;
        this.push(this.pc >> 8); this.push(this.pc & 255); this.push((this.P & ~16) | 32);
        this.P |= 4;
        this.pc = this.rd(0xFFFA) | (this.rd(0xFFFB) << 8);
        this.cyc += 7;
        return;
      }
      if (this.irq && !(this.P & 4)) {
        this.push(this.pc >> 8); this.push(this.pc & 255); this.push((this.P & ~16) | 32);
        this.P |= 4;
        this.pc = this.rd(0xFFFE) | (this.rd(0xFFFF) << 8);
        this.cyc += 7;
        return;
      }

      const op = this.rd(this.pc++), c = op & 3, b = (op >> 2) & 7, a = op >> 5;
      let ea, d;
      this.cx = 0;
      if (c === 1) {
        ea = this.am(b);
        if (a === 4) { if (b !== 2) this.wr(ea, this.A); this.cyc += [6, 3, 2, 5, 6, 4, 5, 5][b]; }
        else {
          d = this.rd(ea);
          switch (a) {
            case 0: this.A |= d; this.zn(this.A); break;
            case 1: this.A &= d; this.zn(this.A); break;
            case 2: this.A ^= d; this.zn(this.A); break;
            case 3: this.adc(d); break;
            case 5: this.A = d; this.zn(this.A); break;
            case 6: this.cmp(this.A, d); break;
            default: this.adc(d ^ 255);
          }
          this.cyc += [6, 3, 2, 4, 5, 4, 4, 4][b] + this.cx;
        }
      } else if (c === 2) {
        if (b === 2) {
          this.cyc += 2;
          if (a < 4) this.A = this.sh(a, this.A);
          else if (a === 4) { this.A = this.X; this.zn(this.A); }
          else if (a === 5) { this.X = this.A; this.zn(this.X); }
          else if (a === 6) { this.X = (this.X - 1) & 255; this.zn(this.X); }
        } else if (b === 0) {
          this.cyc += 2;
          if (op === 0xA2) { this.X = this.rd(this.pc++); this.zn(this.X); }
          else this.pc++;
        } else if (b === 6) {
          this.cyc += 2;
          if (op === 0x9A) this.S = this.X;
          else if (op === 0xBA) { this.X = this.S; this.zn(this.X); }
        } else if (b === 4) {
          this.cyc += 2;
        } else {
          ea = this.am(b === 1 ? 1 : b === 3 ? 3 : b === 5 ? ((a === 4 || a === 5) ? 8 : 5) : (a === 5 ? 6 : 7));
          if (a === 4) { this.wr(ea, this.X); this.cyc += [0, 3, 0, 4, 0, 4, 0, 5][b]; }
          else if (a === 5) { this.X = this.rd(ea); this.zn(this.X); this.cyc += [0, 3, 0, 4, 0, 4, 0, 4][b] + this.cx; }
          else { d = this.sh(a, this.rd(ea)); this.wr(ea, d); this.cyc += [0, 5, 0, 6, 0, 6, 0, 7][b]; }
        }
      } else if (c === 0) {
        if (b === 4) {
          let o = this.rd(this.pc++); o = (o << 24) >> 24;
          this.cyc += 2;
          if (!!(this.P & [128, 64, 1, 2][a >> 1]) === !!(a & 1)) {
            this.cyc++;
            const n = this.pc + o;
            if ((n ^ this.pc) & 0xFF00) this.cyc++;
            this.pc = n & 0xFFFF;
          }
        } else if (b === 0) {
          this.cyc += 2;
          switch (a) {
            case 0: this.pc++; this.push(this.pc >> 8); this.push(this.pc & 255); this.push(this.P | 48); this.P |= 4; this.pc = this.rd(0xFFFE) | (this.rd(0xFFFF) << 8); this.cyc += 5; break;
            case 1: { const ra = this.pc + 1; this.push(ra >> 8); this.push(ra & 255); this.pc = this.rd(this.pc) | (this.rd(this.pc + 1) << 8); this.cyc += 4; break; }
            case 2: this.P = (this.pop() & 0xEF) | 0x20; this.pc = this.pop() | (this.pop() << 8); this.cyc += 4; break;
            case 3: this.pc = ((this.pop() | (this.pop() << 8)) + 1) & 0xFFFF; this.cyc += 4; break;
            case 4: this.pc++; break;
            case 5: this.Y = this.rd(this.pc++); this.zn(this.Y); break;
            case 6: this.cmp(this.Y, this.rd(this.pc++)); break;
            default: this.cmp(this.X, this.rd(this.pc++));
          }
        } else if (b === 2) {
          this.cyc += 2;
          switch (a) {
            case 0: this.push(this.P | 48); this.cyc++; break;
            case 1: this.P = (this.pop() & 0xEF) | 0x20; this.cyc += 2; break;
            case 2: this.push(this.A); this.cyc++; break;
            case 3: this.A = this.pop(); this.zn(this.A); this.cyc += 2; break;
            case 4: this.Y = (this.Y - 1) & 255; this.zn(this.Y); break;
            case 5: this.Y = this.A; this.zn(this.Y); break;
            case 6: this.Y = (this.Y + 1) & 255; this.zn(this.Y); break;
            default: this.X = (this.X + 1) & 255; this.zn(this.X);
          }
        } else if (b === 6) {
          this.cyc += 2;
          switch (a) {
            case 0: this.P &= ~1; break;
            case 1: this.P |= 1; break;
            case 2: this.P &= ~4; break;
            case 3: this.P |= 4; break;
            case 4: this.A = this.Y; this.zn(this.A); break;
            case 5: this.P &= ~0x40; break;
            case 6: this.P &= ~8; break;
            default: this.P |= 8;
          }
        } else if (a === 2 && b === 3) {
          this.pc = this.rd(this.pc) | (this.rd(this.pc + 1) << 8); this.cyc += 3;
        } else if (a === 3 && b === 3) {
          const p = this.rd(this.pc) | (this.rd(this.pc + 1) << 8);
          this.pc = this.rd(p) | (this.rd((p & 0xFF00) | ((p + 1) & 255)) << 8);
          this.cyc += 5;
        } else {
          ea = this.am(b);
          this.cyc += [0, 3, 0, 4, 0, 4, 0, 4][b] + this.cx;
          if (a === 1 && b < 4) this.P = (this.P & ~0xC2) | (this.rd(ea) & 0xC0) | ((this.A & this.rd(ea)) ? 0 : 2);
          else if (a === 4) this.wr(ea, this.Y);
          else if (a === 5) { this.Y = this.rd(ea); this.zn(this.Y); }
          else if (a === 6 && b < 4) this.cmp(this.Y, this.rd(ea));
          else if (a === 7 && b < 4) this.cmp(this.X, this.rd(ea));
        }
      } else {
        this.am(b);
        this.cyc += 3;
      }
    }

    run(n) { while (this.cyc < n) this.stepCpu(); }

    incY() {
      if ((this.v & 0x7000) !== 0x7000) this.v += 0x1000;
      else {
        this.v &= ~0x7000;
        let y = (this.v & 0x3E0) >> 5;
        if (y === 29) { y = 0; this.v ^= 0x800; }
        else if (y === 31) y = 0;
        else y++;
        this.v = (this.v & ~0x3E0) | (y << 5);
      }
    }

    checkSprite0Hit(y) {
      if ((this.mask & 0x18) !== 0x18) return -1;
      const h = (this.ctrl & 0x20) ? 16 : 8;
      const r = y - this.oam[0] - 1;
      if (r < 0 || r >= h) return -1;
      return this.oam[3] < 255 ? this.oam[3] : -1;
    }

    frame(inputBits = 0) {
      this.inputBits = inputBits;
      for (let sl = 0; sl < 262; sl++) {
        const on = this.mask & 0x18;
        if (sl === 241) {
          this.st |= 0x80;
          if (this.ctrl & 0x80) this.nmi = 1;
        }
        if (sl === 261) this.st &= 0x1F;
        const hx = (!this.fastPpu && sl < 240) ? this.checkSprite0Hit(sl) : -1;
        const base = this.tgt;
        this.tgt += 113.667;
        if (hx >= 0) { this.run(base + hx / 3 + 1); this.st |= 0x40; }
        this.run(base + 87);
        if (this.map === 4 && on && (sl < 240 || sl === 261)) this.m3();
        this.run(this.tgt);
        if (on) {
          if (sl < 240) { this.incY(); this.v = (this.v & ~0x41F) | (this.t & 0x41F); }
          else if (sl === 261) this.v = this.t;
        }
      }
      this.cyc -= this.tgt;
      this.tgt = 0;
    }

    reset() {
      this.ram.fill(0); this.nt.fill(0); this.oam.fill(0); this.pal.fill(0); this.sram.fill(0); this.mr.fill(0);
      if (this.map === 1) { this.mr[0] = 16; this.mr[1] = 12; }
      this.ctrl = this.mask = this.st = this.v = this.t = this.fx = this.w = this.oa = this.buf = 0;
      this.irq = this.nmi = 0; this.cyc = this.tgt = 0; this.strobe = 0; this.pidx = 0;
      this.mu();
      this.A = this.X = this.Y = 0;
      this.S = 0xFD;
      this.P = 0x24;
      this.pc = this.rd(0xFFFC) | (this.rd(0xFFFD) << 8);
    }

    saveFastSnapshot() {
      return {
        ram: new Uint8Array(this.ram),
        nt: new Uint8Array(this.nt),
        oam: new Uint8Array(this.oam),
        pal: new Uint8Array(this.pal),
        mr: this.mr.slice(),
        regs: [
          this.A, this.X, this.Y, this.S, this.P, this.pc,
          this.irq, this.nmi, this.ctrl, this.mask, this.st,
          this.v, this.t, this.fx, this.w, this.oa, this.buf,
          this.cyc, this.tgt, this.strobe, this.pidx
        ]
      };
    }

    loadFastSnapshot(snap) {
      this.ram.set(snap.ram);
      this.nt.set(snap.nt);
      this.oam.set(snap.oam);
      this.pal.set(snap.pal);
      for (let i = 0; i < 16; i++) this.mr[i] = snap.mr[i];
      const r = snap.regs;
      [
        this.A, this.X, this.Y, this.S, this.P, this.pc,
        this.irq, this.nmi, this.ctrl, this.mask, this.st,
        this.v, this.t, this.fx, this.w, this.oa, this.buf,
        this.cyc, this.tgt, this.strobe, this.pidx
      ] = r;
      this.mu();
    }
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { MiniNES };
  } else {
    root.MiniNESCore = MiniNES;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
