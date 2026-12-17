#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
原作 Wrecking Crew (NES) 用 Recurrent PPO (CNN + MLP + GRU) 学習スクリプト
Google Colab T4 GPU / 実力連動カリキュラム / 停止時安全保存 / 重みJSON出力対応
"""

import argparse
import base64
import json
import os
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical

GRID_CHANNELS = 20
MAX_ROWS = 8
MAX_COLS = 16
SCALAR_DIM = 38
NUM_ACTIONS = 6
GRU_HIDDEN = 192


def layer_init(layer, std=np.sqrt(2.0), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias_const)
    return layer


class NesActorCriticGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = layer_init(nn.Conv2d(GRID_CHANNELS, 32, kernel_size=3, stride=1, padding=1))
        self.conv2 = layer_init(nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1))
        self.conv3 = layer_init(nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1))
        self.fc_grid = layer_init(nn.Linear(64 * 2 * 4, 128))
        self.fc_scalar = layer_init(nn.Linear(SCALAR_DIM, 64))
        self.fc_fuse = layer_init(nn.Linear(192, 192))

        self.gru = nn.GRU(192, GRU_HIDDEN)
        for name, param in self.gru.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0.0)
            elif "weight" in name:
                nn.init.orthogonal_(param, 1.0)

        self.actor = layer_init(nn.Linear(GRU_HIDDEN, NUM_ACTIONS), std=0.01)
        self.critic = layer_init(nn.Linear(GRU_HIDDEN, 1), std=1.0)

    def encode_features(self, grid, scalar):
        x = torch.relu(self.conv1(grid))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = x.reshape(x.shape[0], -1)
        g_feat = torch.relu(self.fc_grid(x))
        s_feat = torch.relu(self.fc_scalar(scalar))
        cat = torch.cat([g_feat, s_feat], dim=-1)
        return torch.relu(self.fc_fuse(cat))

    def get_states(self, grid, scalar, gru_state, done):
        fused = self.encode_features(grid, scalar)
        batch_size = gru_state.shape[1]
        seq_len = fused.shape[0] // batch_size
        fused = fused.reshape(seq_len, batch_size, 192)
        done = done.reshape(seq_len, batch_size)

        outputs = []
        h = gru_state
        for t in range(seq_len):
            reset_mask = (1.0 - done[t]).view(1, batch_size, 1)
            h = h * reset_mask
            out, h = self.gru(fused[t : t + 1], h)
            outputs.append(out)
        hidden_seq = torch.cat(outputs, dim=0).reshape(seq_len * batch_size, GRU_HIDDEN)
        return hidden_seq, h

    def get_value(self, grid, scalar, gru_state, done):
        hidden_seq, _ = self.get_states(grid, scalar, gru_state, done)
        return self.critic(hidden_seq)

    def get_action_and_value(self, grid, scalar, gru_state, done, action=None):
        hidden_seq, next_h = self.get_states(grid, scalar, gru_state, done)
        logits = self.actor(hidden_seq)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden_seq), next_h

    def export_weights_dict(self, round_digits=5):
        def to_list(tensor):
            arr = tensor.detach().cpu().float().numpy().reshape(-1)
            if round_digits is not None:
                return [round(float(v), round_digits) for v in arr]
            return [float(v) for v in arr]

        return {
            "format": "wrecking-crew-nes-ppo-v1",
            "arch": {
                "grid_channels": GRID_CHANNELS,
                "max_rows": MAX_ROWS,
                "max_cols": MAX_COLS,
                "scalar_dim": SCALAR_DIM,
                "num_actions": NUM_ACTIONS,
                "gru_hidden": GRU_HIDDEN,
            },
            "weights": {
                "conv1_w": to_list(self.conv1.weight),
                "conv1_b": to_list(self.conv1.bias),
                "conv2_w": to_list(self.conv2.weight),
                "conv2_b": to_list(self.conv2.bias),
                "conv3_w": to_list(self.conv3.weight),
                "conv3_b": to_list(self.conv3.bias),
                "fc_grid_w": to_list(self.fc_grid.weight),
                "fc_grid_b": to_list(self.fc_grid.bias),
                "fc_scalar_w": to_list(self.fc_scalar.weight),
                "fc_scalar_b": to_list(self.fc_scalar.bias),
                "fc_fuse_w": to_list(self.fc_fuse.weight),
                "fc_fuse_b": to_list(self.fc_fuse.bias),
                "gru_w_ih": to_list(self.gru.weight_ih_l0),
                "gru_w_hh": to_list(self.gru.weight_hh_l0),
                "gru_b_ih": to_list(self.gru.bias_ih_l0),
                "gru_b_hh": to_list(self.gru.bias_hh_l0),
                "actor_w": to_list(self.actor.weight),
                "actor_b": to_list(self.actor.bias),
            },
        }


class RunningMeanStd:
    """報酬スケール正規化用 (割引収益の分散を追跡)。カリキュラムで報酬の大きさが変わっても critic が追従できる。"""

    def __init__(self, epsilon=1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = epsilon

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        b_mean, b_var, b_count = x.mean(), x.var(), x.size
        delta = b_mean - self.mean
        tot = self.count + b_count
        new_mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta ** 2 * self.count * b_count / tot
        self.mean, self.var, self.count = new_mean, m2 / tot, tot

    def state_dict(self):
        return {"mean": float(self.mean), "var": float(self.var), "count": float(self.count)}

    def load_state_dict(self, d):
        self.mean, self.var, self.count = float(d["mean"]), float(d["var"]), float(d["count"])


def stage_category(stage_name):
    if stage_name == "nes:intro":
        return "intro"
    if stage_name == "nes:basic":
        return "basic"
    if stage_name.startswith("phase"):
        return "real"
    return "special"


class VecNesEnv:
    def __init__(self, worker_js, rom_path, num_workers=4, envs_per_worker=4, seed=42, curriculum=0.0, max_steps=320, real_scale=0.0):
        self.real_scale = real_scale
        self.num_workers = num_workers
        self.envs_per_worker = envs_per_worker
        self.num_envs = num_workers * envs_per_worker
        self.procs = []

        for _ in range(num_workers):
            proc = subprocess.Popen(
                ["node", str(worker_js)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=sys.stderr,
                text=True,
                bufsize=1,
                start_new_session=(os.name != "nt"),
            )
            self.procs.append(proc)

        for w_idx, proc in enumerate(self.procs):
            cmd = {
                "cmd": "init",
                "romPath": str(rom_path),
                "numEnvs": envs_per_worker,
                "seed": seed + w_idx * 10007,
                "curriculum": curriculum,
                "maxSteps": max_steps,
                "realScale": real_scale,
            }
            proc.stdin.write(json.dumps(cmd) + "\n")
            proc.stdin.flush()

        grids, scalars = [], []
        for proc in self.procs:
            resp = json.loads(proc.stdout.readline())
            if not resp.get("ok"):
                raise RuntimeError(f"NES Worker init failed: {resp}")
            g, s = self._decode_obs(resp, envs_per_worker)
            grids.append(g)
            scalars.append(s)

        self.last_grid = np.concatenate(grids, axis=0)
        self.last_scalar = np.concatenate(scalars, axis=0)

    def _decode_obs(self, msg, n):
        g = np.frombuffer(base64.b64decode(msg["grid_b64"]), dtype=np.float32).reshape(
            n, GRID_CHANNELS, MAX_ROWS, MAX_COLS
        ).copy()
        s = np.frombuffer(base64.b64decode(msg["scalar_b64"]), dtype=np.float32).reshape(
            n, SCALAR_DIM
        ).copy()
        return g, s

    def reset_state(self):
        return self.last_grid, self.last_scalar

    def set_curriculum(self, curriculum, max_steps=None, real_scale=None):
        if real_scale is not None:
            self.real_scale = float(real_scale)
        for proc in self.procs:
            cmd = {"cmd": "set_curriculum", "curriculum": float(curriculum), "realScale": float(self.real_scale)}
            if max_steps is not None:
                cmd["maxSteps"] = int(max_steps)
            proc.stdin.write(json.dumps(cmd) + "\n")
            proc.stdin.flush()
        for proc in self.procs:
            proc.stdout.readline()

    def step(self, actions):
        actions_list = [int(a) for a in actions]
        for w_idx, proc in enumerate(self.procs):
            start = w_idx * self.envs_per_worker
            end = start + self.envs_per_worker
            proc.stdin.write(json.dumps({"cmd": "step", "actions": actions_list[start:end]}) + "\n")
            proc.stdin.flush()

        grids, scalars = [], []
        rewards, terminated, truncated, infos = [], [], [], []
        for proc in self.procs:
            resp = json.loads(proc.stdout.readline())
            g, s = self._decode_obs(resp, self.envs_per_worker)
            grids.append(g)
            scalars.append(s)
            rewards.extend(resp["rewards"])
            terminated.extend(resp["terminated"])
            truncated.extend(resp["truncated"])
            infos.extend(resp["infos"])

        self.last_grid = np.concatenate(grids, axis=0)
        self.last_scalar = np.concatenate(scalars, axis=0)
        return (
            self.last_grid,
            self.last_scalar,
            np.asarray(rewards, dtype=np.float32),
            np.asarray(terminated, dtype=np.float32),
            np.asarray(truncated, dtype=np.float32),
            infos,
        )

    def close(self):
        for proc in self.procs:
            try:
                if proc.poll() is None:
                    proc.stdin.write('{"cmd":"close"}\n')
                    proc.stdin.flush()
                    proc.wait(timeout=2)
            except Exception:
                proc.kill()
        self.procs = []


def find_rom_path(user_rom, repo_root):
    if user_rom:
        p = Path(user_rom)
        if not p.exists():
            raise FileNotFoundError(f"指定されたROMが見つかりません: {p}")
        return p

    search_roots = [
        Path("/content/drive/MyDrive"),
        Path("/content"),
        repo_root,
        Path.cwd(),
    ]
    candidates = []
    for base in search_roots:
        if not base.exists():
            continue
        for p in base.glob("*.nes"):
            candidates.append(p)
        for p in base.glob("*/*.nes"):
            candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            ".nes ファイルが見つかりませんでした。\n"
            "Google Drive の MyDrive 直下（またはその1つ下のフォルダ）に .nes を置くか、\n"
            "--rom /content/drive/MyDrive/あなたのROM.nes のようにパスを指定してください。"
        )

    candidates.sort(key=lambda x: (0 if "wreck" in x.name.lower() else 1, len(str(x))))
    return candidates[0]


def verify_js_parity(agent, repo_root):
    rng = np.random.default_rng(123)
    grid_np = rng.uniform(0, 1, size=(1, GRID_CHANNELS, MAX_ROWS, MAX_COLS)).astype(np.float32)
    scalar_np = rng.uniform(-1, 1, size=(1, SCALAR_DIM)).astype(np.float32)
    device = next(agent.parameters()).device

    with torch.no_grad():
        g_t = torch.from_numpy(grid_np).to(device)
        s_t = torch.from_numpy(scalar_np).to(device)
        h_t = torch.zeros((1, 1, GRU_HIDDEN), device=device)
        d_t = torch.zeros((1, 1), device=device)
        hidden_seq, _ = agent.get_states(g_t, s_t, h_t, d_t)
        pt_logits = agent.actor(hidden_seq).cpu().numpy()[0]

    weights_obj = agent.export_weights_dict(round_digits=6)
    ai_core_path = str((repo_root / "nes_rl" / "ai_nes_core.js").resolve())
    js_script = (
        f"const AI = require({json.dumps(ai_core_path)});\n"
        "let buf = '';\n"
        "process.stdin.on('data', d => buf += d);\n"
        "process.stdin.on('end', () => {\n"
        "  const inp = JSON.parse(buf);\n"
        "  const net = new AI.NesActorGRUNet(inp.weights);\n"
        "  const out = net.forward(new Float32Array(inp.grid), new Float32Array(inp.scalar), { greedy: true });\n"
        "  process.stdout.write(JSON.stringify(Array.from(out.logits)));\n"
        "});\n"
    )
    res = subprocess.run(
        ["node", "-e", js_script],
        input=json.dumps({
            "weights": weights_obj,
            "grid": grid_np.reshape(-1).tolist(),
            "scalar": scalar_np.reshape(-1).tolist(),
        }),
        text=True,
        capture_output=True,
        check=True,
    )
    js_logits = np.asarray(json.loads(res.stdout), dtype=np.float32)
    max_diff = float(np.max(np.abs(pt_logits - js_logits)))
    print(f"[Parity Check] PyTorch vs ai_nes_core.js max logits diff = {max_diff:.6f}")
    if max_diff > 1e-3:
        raise RuntimeError(f"JS推論との不一致を検出しました (diff={max_diff})")


def detect_default_save_dir(repo_root):
    drive_root = Path("/content/drive/MyDrive")
    if drive_root.exists():
        return drive_root / "wrecking_crew_nes_rl"
    return repo_root / "nes_rl" / "checkpoints"


def save_weights_json(agent, out_path, meta=None):
    data = agent.export_weights_dict(round_digits=5)
    if meta:
        data["meta"] = meta
    tmp_path = str(out_path) + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    os.replace(tmp_path, out_path)


def calc_max_ep_steps(curriculum, max_ep_steps):
    # 以前は curr**0.8 で序盤に急増していた。線形・緩やかにして観測(経過率)の揺れを抑える
    base = min(500, max_ep_steps)
    return int(base + (max_ep_steps - base) * curriculum)


def main():
    parser = argparse.ArgumentParser(description="Wrecking Crew NES Recurrent PPO Trainer")
    parser.add_argument("--rom", type=str, default="", help=".nes ROMファイルのパス(省略時はDrive等を自動検索)")
    parser.add_argument("--total-timesteps", type=int, default=12_000_000)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--envs-per-worker", type=int, default=4)
    parser.add_argument("--num-steps", type=int, default=256)
    parser.add_argument("--chunk-len", type=int, default=32)
    parser.add_argument("--num-minibatches", type=int, default=4)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--max-ep-steps", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--gamma", type=float, default=0.996)
    parser.add_argument("--gae-lambda", type=float, default=0.96)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef-start", type=float, default=0.015)
    parser.add_argument("--ent-coef-end", type=float, default=0.005)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--idle-limit", type=int, default=240, help="進捗なしがこのstep続くと打ち切り(0で無効)。棒立ち対策")
    parser.add_argument("--real-promote-thr", type=float, default=0.5,
                        help="原作ステージ(壁を間引いたもの)の直近クリア率がこれ以上で、残す壁を増やす")
    parser.add_argument("--vf-clip", action="store_true", help="旧来のvalue clippingを有効化(非推奨)")
    parser.add_argument("--no-reward-norm", action="store_true", help="報酬の正規化を無効化")
    parser.add_argument("--target-kl", type=float, default=0.03, help="0で無効。超えたらそのupdateのepochを打ち切る")
    parser.add_argument("--promote-thr", type=float, default=0.55, help="この直近クリア率以上でカリキュラムを上げる")
    parser.add_argument("--init-weights", type=str, default="", help="重みだけ引き継ぐ(optimizer/step/curriculumは新規)")
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--save-dir", type=str, default="")
    parser.add_argument("--save-interval", type=int, default=15)
    parser.add_argument("--resume", type=str, default="auto")
    parser.add_argument("--reset-curriculum", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.environ["NES_IDLE_LIMIT"] = str(args.idle_limit)  # env_worker.js(子プロセス)へ引き継ぐ

    repo_root = Path(__file__).resolve().parent.parent
    save_dir = Path(args.save_dir) if args.save_dir else detect_default_save_dir(repo_root)
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Setup] 保存先フォルダ: {save_dir}")

    rom_path = find_rom_path(args.rom, repo_root)
    print(f"[Setup] 使用ROM: {rom_path}")

    worker_js = repo_root / "nes_rl" / "env_worker.js"
    chk = subprocess.run(["node", str(worker_js), "--check", str(rom_path)], text=True, capture_output=True)
    if chk.returncode != 0:
        raise RuntimeError(f"ROM起動チェックに失敗しました:\n{chk.stderr or chk.stdout}")
    print(chk.stdout.strip())

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] Device: {device}")

    agent = NesActorCriticGRU().to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    global_step = 0
    update_idx = 0
    curriculum = 0.0
    best_score = -1e9
    recent_cleared = deque(maxlen=100)
    curr_window_cleared = deque(maxlen=150)
    recent_returns = deque(maxlen=100)
    recent_steps = deque(maxlen=100)
    recent_fail = deque(maxlen=100)
    recent_trunc = deque(maxlen=100)
    cat_cleared = {k: deque(maxlen=200) for k in ("intro", "basic", "special", "real")}
    recent_idle = deque(maxlen=100)
    real_scale = 0.0                       # 原作ステージの規模(0:壁3個 … 1:全部)
    real_window = deque(maxlen=80)
    real_fail = deque(maxlen=100)
    real_trunc = deque(maxlen=100)
    trunc_remain = deque(maxlen=100)
    reward_rms = RunningMeanStd()
    use_reward_norm = not args.no_reward_norm
    updates_since_promo = 0

    resume_path = None
    if args.resume == "auto":
        cand = save_dir / "latest.pt"
        if cand.exists():
            resume_path = cand
    elif args.resume != "none":
        resume_path = Path(args.resume)

    if resume_path and resume_path.exists():
        print(f"[Resume] チェックポイント読み込み: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        agent.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        global_step = int(ckpt.get("global_step", 0))
        update_idx = int(ckpt.get("update_idx", 0))
        if args.reset_curriculum:
            real_scale = 0.0
            curriculum = 0.0
            best_score = -1e9
            print(f"[Resume] 重みを引き継ぎ、難易度のみ curr=0.00 にリセットします (step={global_step:,})")
        else:
            curriculum = float(ckpt.get("curriculum", 0.0))
            real_scale = float(ckpt.get("real_scale", 0.0))
            best_score = float(ckpt.get("best_score", -1e9))
            for v in ckpt.get("recent_cleared", []):
                recent_cleared.append(v)
                curr_window_cleared.append(v)
            for v in ckpt.get("recent_returns", []):
                recent_returns.append(v)
            if "reward_rms" in ckpt:
                reward_rms.load_state_dict(ckpt["reward_rms"])
            print(f"[Resume] 続きから再開: step={global_step:,}, update={update_idx}, curriculum={curriculum:.3f}, real_scale={real_scale:.2f}")
    elif args.init_weights:
        ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)
        agent.load_state_dict(ckpt["model"])
        print(f"[Init] 重みのみ読み込み: {args.init_weights} (optimizer / step / curriculum は新規)")
    else:
        print("[Start] 新規学習を開始します")

    verify_js_parity(agent, repo_root)

    if args.export_only:
        out_json = save_dir / "weights_latest.json"
        save_weights_json(agent, out_json, {"global_step": global_step, "curriculum": curriculum})
        print(f"[Export] 書き出し完了: {out_json}")
        return

    num_envs = args.num_workers * args.envs_per_worker
    assert args.num_steps % args.chunk_len == 0
    chunks_per_env = args.num_steps // args.chunk_len
    total_chunks = num_envs * chunks_per_env
    assert total_chunks % args.num_minibatches == 0
    chunks_per_mb = total_chunks // args.num_minibatches

    stop_requested = {"flag": False}
    prev_sigint = signal.getsignal(signal.SIGINT)

    def handle_sigint(signum, frame):
        if stop_requested["flag"]:
            if callable(prev_sigint):
                prev_sigint(signum, frame)
            raise KeyboardInterrupt
        stop_requested["flag"] = True
        print("\n[Stop] 停止要求を受け取りました。現在の1更新を完了して保存します...")

    signal.signal(signal.SIGINT, handle_sigint)

    cur_max_steps = calc_max_ep_steps(curriculum, args.max_ep_steps)
    envs = VecNesEnv(
        worker_js=worker_js,
        rom_path=rom_path,
        num_workers=args.num_workers,
        envs_per_worker=args.envs_per_worker,
        seed=args.seed,
        curriculum=curriculum,
        max_steps=cur_max_steps,
        real_scale=real_scale,
    )

    def save_checkpoint_and_json(clear_rate, mean_ret, check_best=True):
        nonlocal best_score
        ckpt = {
            "model": agent.state_dict(),
            "optimizer": optimizer.state_dict(),
            "global_step": global_step,
            "update_idx": update_idx,
            "curriculum": curriculum,
            "real_scale": real_scale,
            "best_score": best_score,
            "recent_cleared": list(recent_cleared),
            "recent_returns": list(recent_returns),
            "reward_rms": reward_rms.state_dict(),
        }
        latest_pt = save_dir / "latest.pt"
        tmp_pt = str(latest_pt) + ".tmp"
        torch.save(ckpt, tmp_pt)
        os.replace(tmp_pt, latest_pt)

        meta = {
            "global_step": global_step,
            "curriculum": round(curriculum, 3),
            "clear_rate": round(clear_rate, 3),
            "mean_return": round(mean_ret, 2),
        }
        save_weights_json(agent, save_dir / "weights_latest.json", meta)

        if check_best and len(curr_window_cleared) >= 40:
            eval_score = curriculum * 100.0 + clear_rate * 50.0 + mean_ret * 0.5
            if eval_score > best_score:
                best_score = eval_score
                ckpt["best_score"] = best_score
                torch.save(ckpt, save_dir / "best.pt")
                save_weights_json(agent, save_dir / "weights_best.json", meta)
                print(f"  -> [Best 更新] weights_best.json 保存 (score={best_score:.1f})")

    try:
        obs_grid_np, obs_scalar_np = envs.reset_state()
        next_grid = torch.from_numpy(obs_grid_np).to(device)
        next_scalar = torch.from_numpy(obs_scalar_np).to(device)
        next_done = torch.zeros(num_envs, device=device)
        next_gru_state = torch.zeros((1, num_envs, GRU_HIDDEN), device=device)

        b_grids = torch.zeros((args.num_steps, num_envs, GRID_CHANNELS, MAX_ROWS, MAX_COLS), device=device)
        b_scalars = torch.zeros((args.num_steps, num_envs, SCALAR_DIM), device=device)
        b_actions = torch.zeros((args.num_steps, num_envs), dtype=torch.long, device=device)
        b_logprobs = torch.zeros((args.num_steps, num_envs), device=device)
        b_rewards = torch.zeros((args.num_steps, num_envs), device=device)
        b_dones = torch.zeros((args.num_steps, num_envs), device=device)
        b_values = torch.zeros((args.num_steps, num_envs), device=device)
        b_hiddens = torch.zeros((args.num_steps, num_envs, GRU_HIDDEN), device=device)

        start_time = time.time()
        session_start_step = global_step
        ret_acc = np.zeros(num_envs, dtype=np.float64)

        while global_step < args.total_timesteps:
            update_idx += 1
            frac = min(1.0, global_step / max(1, args.total_timesteps))
            cur_lr = args.lr * max(0.15, 1.0 - 0.85 * frac)
            optimizer.param_groups[0]["lr"] = cur_lr
            cur_ent = args.ent_coef_start + (args.ent_coef_end - args.ent_coef_start) * frac

            for step in range(args.num_steps):
                global_step += num_envs
                b_grids[step] = next_grid
                b_scalars[step] = next_scalar
                b_dones[step] = next_done
                b_hiddens[step] = (next_gru_state * (1.0 - next_done).view(1, num_envs, 1)).squeeze(0)

                with torch.no_grad():
                    action, logprob, _, value, next_gru_state = agent.get_action_and_value(
                        next_grid, next_scalar, next_gru_state, next_done
                    )
                    b_values[step] = value.flatten()
                b_actions[step] = action
                b_logprobs[step] = logprob

                ng_np, ns_np, rew_np, term_np, trunc_np, infos = envs.step(action.cpu().numpy())
                done_np = np.maximum(term_np, trunc_np)
                if use_reward_norm:
                    ret_acc = ret_acc * args.gamma + rew_np
                    reward_rms.update(ret_acc)
                    ret_acc[done_np > 0] = 0.0
                    scaled = np.clip(rew_np / np.sqrt(reward_rms.var + 1e-8), -10.0, 10.0).astype(np.float32)
                else:
                    scaled = rew_np
                b_rewards[step] = torch.from_numpy(scaled).to(device)

                next_grid = torch.from_numpy(ng_np).to(device)
                next_scalar = torch.from_numpy(ns_np).to(device)
                next_done = torch.from_numpy(done_np).to(device)

                for info in infos:
                    c_val = 1.0 if info["cleared"] else 0.0
                    recent_cleared.append(c_val)
                    curr_window_cleared.append(c_val)
                    recent_returns.append(info["epReturn"])
                    recent_steps.append(info["steps"])
                    recent_fail.append(1.0 if info.get("failed") else 0.0)
                    recent_trunc.append(1.0 if info.get("truncated") else 0.0)
                    recent_idle.append(1.0 if info.get("idle") else 0.0)
                    if info.get("truncated"):
                        trunc_remain.append(float(info.get("remainTargets", 0)))
                    _cat = stage_category(info.get("stageName", ""))
                    cat_cleared[_cat].append(c_val)
                    if _cat == "real":
                        real_window.append(c_val)
                        real_fail.append(1.0 if info.get("failed") else 0.0)
                        real_trunc.append(1.0 if info.get("truncated") else 0.0)

            with torch.no_grad():
                next_value = agent.get_value(next_grid, next_scalar, next_gru_state, next_done).reshape(1, -1)
                b_advantages = torch.zeros_like(b_rewards)
                lastgaelam = 0.0
                for t in reversed(range(args.num_steps)):
                    if t == args.num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value[0]
                    else:
                        nextnonterminal = 1.0 - b_dones[t + 1]
                        nextvalues = b_values[t + 1]
                    delta = b_rewards[t] + args.gamma * nextvalues * nextnonterminal - b_values[t]
                    lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                    b_advantages[t] = lastgaelam
                b_returns = b_advantages + b_values

            def to_chunks(tensor, extra_shape=()):
                t = tensor.reshape(chunks_per_env, args.chunk_len, num_envs, *extra_shape)
                t = t.permute(0, 2, 1, *range(3, t.ndim))
                return t.reshape(total_chunks, args.chunk_len, *extra_shape)

            c_grids = to_chunks(b_grids, (GRID_CHANNELS, MAX_ROWS, MAX_COLS))
            c_scalars = to_chunks(b_scalars, (SCALAR_DIM,))
            c_actions = to_chunks(b_actions)
            c_logprobs = to_chunks(b_logprobs)
            c_advantages = to_chunks(b_advantages)
            c_returns = to_chunks(b_returns)
            c_values = to_chunks(b_values)
            c_dones = to_chunks(b_dones)
            c_init_h = b_hiddens.reshape(chunks_per_env, args.chunk_len, num_envs, GRU_HIDDEN)[:, 0].reshape(
                total_chunks, GRU_HIDDEN
            )

            chunk_indices = np.arange(total_chunks)
            pg_losses, v_losses, ent_losses, kls = [], [], [], []
            stop_epochs = False

            for epoch in range(args.update_epochs):
                if stop_epochs:
                    break
                np.random.shuffle(chunk_indices)
                for start in range(0, total_chunks, chunks_per_mb):
                    mb_idx = chunk_indices[start : start + chunks_per_mb]
                    mb_g = c_grids[mb_idx].permute(1, 0, 2, 3, 4).reshape(-1, GRID_CHANNELS, MAX_ROWS, MAX_COLS)
                    mb_s = c_scalars[mb_idx].permute(1, 0, 2).reshape(-1, SCALAR_DIM)
                    mb_a = c_actions[mb_idx].permute(1, 0).reshape(-1)
                    mb_old_lp = c_logprobs[mb_idx].permute(1, 0).reshape(-1)
                    mb_adv = c_advantages[mb_idx].permute(1, 0).reshape(-1)
                    mb_ret = c_returns[mb_idx].permute(1, 0).reshape(-1)
                    mb_old_v = c_values[mb_idx].permute(1, 0).reshape(-1)
                    mb_d = c_dones[mb_idx].permute(1, 0)
                    mb_h0 = c_init_h[mb_idx].unsqueeze(0)

                    mb_d_seq = mb_d.clone()
                    mb_d_seq[0] = 0.0

                    _, newlogprob, entropy, newvalue, _ = agent.get_action_and_value(
                        mb_g, mb_s, mb_h0, mb_d_seq, mb_a
                    )

                    logratio = newlogprob - mb_old_lp
                    ratio = logratio.exp()
                    mb_adv_norm = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv_norm * ratio
                    pg_loss2 = -mb_adv_norm * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    newvalue = newvalue.view(-1)
                    if args.vf_clip:
                        v_loss_unclipped = (newvalue - mb_ret) ** 2
                        v_clipped = mb_old_v + torch.clamp(newvalue - mb_old_v, -args.clip_coef, args.clip_coef)
                        v_loss_clipped = (v_clipped - mb_ret) ** 2
                        v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                    else:
                        v_loss = 0.5 * ((newvalue - mb_ret) ** 2).mean()

                    ent_loss = entropy.mean()
                    loss = pg_loss - cur_ent * ent_loss + args.vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - logratio).mean().item()
                    kls.append(approx_kl)
                    pg_losses.append(pg_loss.item())
                    v_losses.append(v_loss.item())
                    ent_losses.append(ent_loss.item())

                if args.target_kl > 0 and np.mean(kls[-args.num_minibatches:]) > args.target_kl * 1.5:
                    stop_epochs = True

            clear_rate = float(np.mean(recent_cleared)) if len(recent_cleared) > 0 else 0.0
            win_clr = float(np.mean(curr_window_cleared)) if len(curr_window_cleared) > 0 else 0.0
            mean_ret = float(np.mean(recent_returns)) if len(recent_returns) > 0 else 0.0
            mean_ep_len = float(np.mean(recent_steps)) if len(recent_steps) > 0 else 0.0

            # --- カリキュラム制御 ---------------------------------------------
            # ステージ混合がなだらかになったので、昇格は小刻み・降格はほぼ無効 (往復を防ぐ)。
            prev_curr = curriculum
            updates_since_promo += 1
            if len(curr_window_cleared) >= 60:
                if win_clr >= max(0.75, args.promote_thr + 0.15):
                    curriculum = min(1.0, curriculum + 0.02)
                elif win_clr >= args.promote_thr:
                    curriculum = min(1.0, curriculum + 0.01)
                elif len(curr_window_cleared) >= 150 and win_clr < 0.05 and curriculum > 0.0:
                    curriculum = max(0.0, curriculum - 0.01)  # 崩壊時の保険のみ

            if curriculum != prev_curr:
                curr_window_cleared.clear()
                cur_max_steps = calc_max_ep_steps(curriculum, args.max_ep_steps)
                envs.set_curriculum(curriculum, max_steps=cur_max_steps)
                if curriculum > prev_curr:
                    updates_since_promo = 0

            # --- 原作ステージの規模(橋渡し)制御 ---------------------------------
            # 壁を間引いた原作ステージを解けるようになったら、残す壁の数と出題の幅を増やす。
            if len(real_window) >= 40 and real_scale < 1.0:
                if float(np.mean(real_window)) >= args.real_promote_thr:
                    real_scale = min(1.0, real_scale + 0.05)
                    real_window.clear()
                    envs.set_curriculum(curriculum, max_steps=cur_max_steps, real_scale=real_scale)

            # 全体の指標(clearedの二重集計を避けるためここで算出)
            def fmt_cat(k):
                d = cat_cleared[k]
                return f"{100*np.mean(d):3.0f}%" if len(d) >= 10 else "  --"

            all_pg = np.mean(pg_losses)
            ev = 1.0 - float(torch.var(b_returns - b_values) / (torch.var(b_returns) + 1e-8))
            elapsed = max(1e-6, time.time() - start_time)
            sps = int((global_step - session_start_step) / elapsed)
            print(
                f"upd={update_idx:4d} step={global_step:8,d} sps={sps:4d} "
                f"curr={curriculum:.2f} rs={real_scale:.2f} clr={clear_rate*100:5.1f}% ret={mean_ret:6.2f} "
                f"len={mean_ep_len:5.0f} pg={all_pg:+.3f} v={np.mean(v_losses):.3f} "
                f"ent={np.mean(ent_losses):.3f} kl={np.mean(kls):.4f} ev={ev:+.2f} | "
                f"intro={fmt_cat('intro')} basic={fmt_cat('basic')} spec={fmt_cat('special')} real={fmt_cat('real')}"
                f"(死{100*np.mean(real_fail) if real_fail else 0:.0f}/時間切{100*np.mean(real_trunc) if real_trunc else 0:.0f}) | "
                f"fail={100*np.mean(recent_fail) if recent_fail else 0:3.0f}% "
                f"trunc={100*np.mean(recent_trunc) if recent_trunc else 0:3.0f}% "
                f"idle={100*np.mean(recent_idle) if recent_idle else 0:3.0f}% "
                f"rem={np.mean(trunc_remain) if trunc_remain else 0:4.1f} stall={updates_since_promo}"
            )

            if stop_requested["flag"]:
                save_checkpoint_and_json(clear_rate, mean_ret, check_best=True)
                print(f"[Stop] 最新状態を保存して安全に停止しました (step={global_step:,})")
                break

            if update_idx % args.save_interval == 0 or global_step >= args.total_timesteps:
                save_checkpoint_and_json(clear_rate, mean_ret, check_best=True)

    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        envs.close()
        print("[Done] 全Nodeワーカーを安全に終了しました。")


if __name__ == "__main__":
    main()
