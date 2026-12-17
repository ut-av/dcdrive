# Deploying the quantized roboracer policy — step by step

Goal: serve the INT4-quantized, distilled 4B roboracer driving policy on a
**TACC GPU compute node** (reached via an SSH tunnel) or an **8 GB+ UTCS GPU
desktop**, confirm it produces sane output, then drive the car with it and fold
new DAgger data back into training.

---

## 0. Prerequisites

- Your **TACC** account and course allocation (or an 8 GB+ UTCS GPU workstation
  for local inference).
- The F1TENTH car reachable over the lab's WireGuard VPN.
- `uv` installed and [`ut-av/dcdrive`](https://github.com/ut-av/dcdrive) (`roboracer-action-policy` branch) cloned.
- **Outbound internet on first launch** (or a pre-populated Hugging Face cache):
  `model_best_4200_int4/` ships weights without tokenizer files, so the server
  fetches the `Qwen/Qwen3-VL-4B-Instruct` text tokenizer from Hugging Face into
  `$HF_HOME` (or `~/.cache/huggingface`) on first launch. No HF token is needed.

> **Making it fully offline (optional).** `model_best_4200_int4/` contains
> `config.json` and `model.safetensors`. Re-exporting through
> `quantize_int4.py` also copies the tokenizer, processor, and `vision_encoder/`
> files into the checkpoint directory so no Hugging Face fetch is required.

---

## 1. Environment & model setup (TACC or GPU desktop)

On **TACC**, keep repositories and persistent checkpoints in `$WORK`, and place
caches, datasets, and temporary outputs in `$SCRATCH` (do not fill your `$HOME`
quota). Never run GPU workloads or heavy conversions on a TACC login node.

```bash
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export HF_HOME="$SCRATCH/.cache/huggingface"
mkdir -p "$UV_CACHE_DIR" "$HF_HOME"

git clone -b roboracer-action-policy https://github.com/ut-av/dcdrive.git "$WORK/dcdrive"
cd "$WORK/dcdrive"

# Setup venv & dependencies (use cu128-train on CUDA 12.x drivers, cu130-train on CUDA 13.x)
uv venv --python 3.13
UV_CACHE_DIR="$UV_CACHE_DIR" uv sync --group cu128-train --extra train
UV_CACHE_DIR="$UV_CACHE_DIR" VIRTUAL_ENV=.venv .venv/bin/uv pip install bitsandbytes
```

Stage your checkpoints and update `tokenizer.vae_path` inside `config.json` so
it points to your local `Wan2.2_VAE_fp16.pth`:

```bash
mkdir -p "$WORK/models"
cp -r "$COURSE_SHARED/model_best_4200_int4" "$WORK/models/"
cp "$COURSE_SHARED/Wan2.2_VAE_fp16.pth" "$WORK/models/"

python3 -c '
import json, os, pathlib
cfg_path = pathlib.Path(os.environ["WORK"]) / "models/model_best_4200_int4/config.json"
cfg = json.loads(cfg_path.read_text())
cfg["tokenizer"]["vae_path"] = str(pathlib.Path(os.environ["WORK"]) / "models/Wan2.2_VAE_fp16.pth")
cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
'
```

*(On an 8 GB+ UTCS GPU desktop, substitute `/var/local/$USER` for `$WORK` and `$SCRATCH`.)*

---

## 2. Launch the inference server

### Option A: TACC GPU compute node (`idev` / `sbatch`)

Never run inference on a TACC login node. Start an interactive GPU session (for
example on Lonestar6; adjust partition/time/allocation for your TACC system):

```bash
idev -p gpu-a100-small -N 1 -n 1 -t 01:00:00 -A <allocation>
```

On the allocated compute node:

```bash
hostname -s   # note compute node hostname, e.g. c301-001
cd "$WORK/dcdrive"
.venv/bin/python3 -m cosmos_framework.scripts.action_policy_server_roboracer \
  --checkpoint-path "$WORK/models/model_best_4200_int4" \
  --vae-path "$WORK/models/Wan2.2_VAE_fp16.pth" \
  --eval-root "$SCRATCH/roboracer_lerobot_eval" \
  --port 18766 \
  > "$SCRATCH/roboracer_int4_server.log" 2>&1 &

tail -f "$SCRATCH/roboracer_int4_server.log"   # watch for "ready" + "listening on ws://0.0.0.0:18766"
```

Open an SSH port-forwarding tunnel so your car (or WireGuard-connected laptop)
can reach the compute node's port `18766`:

```bash
# Directly from the car (client connects to --server-ip 127.0.0.1 --server-port 18766):
ssh -N -L 18766:<compute-node>:18766 <tacc-user>@<tacc-host>
```

### Option B: 8 GB+ UTCS GPU workstation

Because the INT4 checkpoint + fp16 VAE uses `~5.7 GB` VRAM, an 8 GB+ workstation
(e.g., `nuummite.cs.utexas.edu` with an NVIDIA T1000 8 GB) can host the server
locally for lower-latency tethered rollouts:

```bash
nvidia-smi   # verify GPU memory is free
cd /var/local/$USER/dcdrive
CUDA_VISIBLE_DEVICES=0 \
setsid nohup .venv/bin/python3 -m cosmos_framework.scripts.action_policy_server_roboracer \
  --checkpoint-path /var/local/$USER/models/model_best_4200_int4 \
  --vae-path /var/local/$USER/models/Wan2.2_VAE_fp16.pth \
  --eval-root /var/local/$USER/roboracer_lerobot_eval \
  --port 18766 \
  < /dev/null > /tmp/roboracer_int4_server_$USER.log 2>&1 &

tail -f /tmp/roboracer_int4_server_$USER.log
```

**Note on `--vae-path`:** For HF/INT4 checkpoints, the server reads
`tokenizer.vae_path` from `model_best_4200_int4/config.json` (step 1); the CLI
`--vae-path` flag only applies to legacy DCP checkpoints.

If you see a Python traceback instead of `"ready"`, stop and inspect the
traceback before proceeding to the car.

---

## 3. Smoke-test with a fake request (no car needed)

On the server host (or anywhere with an active SSH tunnel to `localhost:18766`):

```python
import asyncio, msgpack, numpy as np, websockets

async def main():
    async with websockets.connect("ws://localhost:18766", max_size=None) as ws:
        print("handshake:", msgpack.unpackb(await ws.recv(), raw=False))
        image = (np.random.rand(256, 256, 3) * 255).astype(np.uint8)
        req = {"image": image.tobytes(), "shape": list(image.shape), "direction": "loop_ccw"}
        await ws.send(msgpack.packb(req))
        result = msgpack.unpackb(await ws.recv(), raw=False)
        if "error" in result:
            print("SERVER ERROR:", result["error"])
        else:
            print("curvature[:5]:", result["curvature"][:5])
            print("velocity[:5]:", result["velocity"][:5])
            print("SUCCESS")

asyncio.run(main())
```

Expected: `curvature` roughly in `[-1, 1]` (1/m), `velocity` roughly in `[0, 2]`
(m/s), no `NaN`, and no `SERVER ERROR`.

---

## 4. Prepare the car & Airfield container

On your car (`ssh utavXX@<car-ip>`):

```bash
cd ~/roboracer_ws
airfield project up navstack   # or teleop for camera + VESC + GUI
```

Copy the client scripts from `ut-av/dcdrive/car_deploy/` into `~/roboracer_ws/packages/ut_automata/`
(or `/tmp/`), then open a shell inside `ut_automata` (which provides
`python3-websockets` and `python3-msgpack`):

```bash
airfield package shell ut_automata
```

---

## 5. Dry-run sanity check (inside the `ut_automata` container)

```bash
python3 ~/workspace/src/ut_automata/roboracer_chunk_buffered_client.py \
  --server-ip 127.0.0.1 \
  --server-port 18766
```

*(Replace `127.0.0.1` with `<server-ip>` if connecting directly to a WireGuard-accessible GPU workstation instead of an SSH tunnel.)*

Watch the logged curvature/velocity while moving the car manually — confirm it
looks sane (no `NaN`, no constant clamping). Press `Ctrl+C` to stop.

---

## 6. Choosing a navigation or social behavior

The server conditions on a text caption selected via `--direction` (mapped
server-side to the exact trained caption string):

| Token | Behavior |
|---|---|
| `loop_ccw` | Counter-clockwise around a large indoor loop |
| `loop_cw` | Clockwise around a large indoor loop |
| `oval_ccw` | Counter-clockwise around a large oval track |
| `circle_ccw` | Counter-clockwise around a circular track |
| `rect_small_ccw` | Counter-clockwise around a small rectangular track |
| `rect_small_cw` | Clockwise around a small rectangular track |
| `rect_med_ccw` | Counter-clockwise around a medium rectangular track |
| `square_ccw` | Counter-clockwise around a square track |
| `pass_right` | Pass a person on the right |
| `pass_left` | Pass a person on the left |
| `wait` | Wait for a person to pass |

To cycle randomly across the three social behaviors (`pass_right`, `pass_left`, `wait`), use `social_baseline.py`:

```bash
python3 ~/workspace/src/ut_automata/social_baseline.py --server-ip 127.0.0.1 --server-port 18766 --live
```

Note: `social_baseline.py` accepts `--record-bag` on the command line for CLI
compatibility but does not spawn `ros2 bag record`. Use
`roboracer_chunk_buffered_client.py --record-bag ...` for DAgger recording.

There is also `--caption "..."` on `roboracer_chunk_buffered_client.py` for
zero-shot free-form text experiments outside the trained token table above.

---

## 7. Drive live, recording the session

```bash
python3 ~/workspace/src/ut_automata/roboracer_chunk_buffered_client.py \
  --server-ip 127.0.0.1 \
  --server-port 18766 \
  --live \
  --direction loop_ccw \
  --record-bag roboracer_$(date +%Y%m%d_%H%M%S)_dagger
```

Hold `R1` to enable autonomous mode; nudge the joystick whenever you want to
correct it (instantly overrides per-axis). Press `Ctrl+C` when finished so the
bag finalizes cleanly. Then exit your TACC `idev` allocation (or `scancel` your
Slurm job) so allocation hours are not wasted.

---

## 8. Fold DAgger bags back into TACC training

Transfer the recorded bag to `$SCRATCH/roboracer_bags` on TACC and run
conversion + training via `idev` or `sbatch`:

```bash
scp -r roboracer_<timestamp>_dagger <tacc-user>@<tacc-host>:"\$SCRATCH/roboracer_bags/"
```

On a TACC compute node (`idev` or `sbatch`):

```bash
cd "$WORK/dcdrive"
.venv/bin/python3 scan_roboracer_bag_quality.py --bags-dir "$SCRATCH/roboracer_bags"

# Add the new bag name to your train list in team_bag_split.json, then convert:
.venv/bin/python3 convert_roboracer_to_lerobot.py \
  --bags-dir "$SCRATCH/roboracer_bags" \
  --output-dir "$SCRATCH/roboracer_lerobot_train" \
  --bag-split-json team_bag_split.json \
  --split train

.venv/bin/python3 compute_roboracer_stats.py --train-root "$SCRATCH/roboracer_lerobot_train"
```

---

## Troubleshooting

1. **GPU out of memory** — check `nvidia-smi`; INT4 checkpoint + fp16 VAE requires `~5.7 GB` minimum.
2. **Client cannot connect to `ws://127.0.0.1:18766`** — confirm the SSH tunnel to `<compute-node>:18766` is active and the server log shows `listening on ws://0.0.0.0:18766`.
3. **High latency over SSH tunnel** — verify TACC node allocation health or move live inference to an 8 GB+ UTCS GPU workstation over WireGuard.
4. **Dry-run predictions show `NaN` or constant clamping** — stop before enabling `--live`; verify `config.json` `tokenizer.vae_path` and `roboracer_stats.json`.
