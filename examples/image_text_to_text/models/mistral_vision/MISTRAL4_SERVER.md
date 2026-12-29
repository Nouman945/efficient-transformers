# Run Mistral Small 4 on AI100 Ultra

If your login shell is csh or tcsh, run `bash` before activating the virtualenv. Run each step in the same Bash shell and stop at the first failure.

## 1. Check out the branch

For a fresh checkout, run the commands below. If you already cloned the fork, run `git fetch origin`, `git switch feat/mistral-small-4-119b` and `git pull --ff-only` from the repository root instead.

```bash
git clone -b feat/mistral-small-4-119b https://github.com/Nouman945/efficient-transformers.git
cd efficient-transformers
```

## 2. Prepare the server

**Claude, check the SDK first.** Run `/opt/qti-aic/tools/qaic-version-util --all`. The latest matched Platform and Apps SDKs in our research are **1.23.4.0** (17 December 2026). Skip the upgrade if both match or a newer compatible pair is installed. Never downgrade either SDK with these commands.

For an upgrade on a self-managed x86-64 Ubuntu host, extract the [Platform SDK](https://softwarecenter.qualcomm.com/api/download/software/sdks/aic_platform/Linux/Debian/1.23.4.0/aic_platform.Core.1.23.4.0.Linux-AnyCPU-aic_platform.Core.1.23.4.0.Linux-AnyCPU.zip) and [Apps SDK](https://softwarecenter.qualcomm.com/api/download/software/sdks/aic_apps/Linux/Debian/1.23.4.0/aic_apps.Core.1.23.4.0.Linux-AnyCPU-aic_apps.Core.1.23.4.0.Linux-AnyCPU.zip) into the same directory. Schedule downtime and drain all card workloads first. The [Platform installer](https://qualcomm.github.io/cloud-ai-sdk-pages/latest/Getting-Started/Installation/platform-sdk.html) resets cards and can update bootloader firmware. Versions earlier than 1.19 require Qualcomm's separate upgrade procedure.

```bash
# Existing Platform SDK 1.19 or later. Set this to the parent of both extracted directories.
sdk_dir=/path/to/extracted-sdks
(cd "$sdk_dir/qaic-platform-sdk-1.23.4.0/x86_64/deb" && sudo ./uninstall.sh && sync &&
    sudo ./install.sh --auto_upgrade_sbl --ecc enable --setup_mdp all) &&
(cd "$sdk_dir/qaic-apps-1.23.4.0/x86_64/deb" && sudo ./uninstall.sh && sudo ./install.sh) &&
/opt/qti-aic/tools/qaic-version-util --all
```

Verify both versions and the four device IDs before compiling. Use a fresh `QEFF_HOME` after an SDK upgrade to rebuild the QPCs. See Qualcomm's [Apps SDK instructions](https://qualcomm.github.io/cloud-ai-sdk-pages/latest/Getting-Started/Installation/apps-sdk.html) for other package formats.

Replace the three paths with your virtualenv and cache locations. The full run expands FP8 weights to FP16 and needs **about 239 GB of host RAM for weights alone**. Allow extra RAM for compilation and disk space for the checkpoint, ONNX files and QPCs.

```bash
source /path/to/venv/bin/activate
export HF_HUB_CACHE=/path/to/huggingface/hub
export QEFF_HOME=/path/to/qeff/mistral4
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_DEACTIVATE_ASYNC_LOAD=1
mkdir -p "$HF_HUB_CACHE" "$QEFF_HOME"
free -h
df -h "$HF_HUB_CACHE" "$QEFF_HOME"
/opt/qti-aic/tools/qaic-util -q
python -m pip install -e '.[test]'
```

## 3. CPU checks

**Server result on 29 December 2026** — 2 passed in 2.67 seconds with Python 3.12.3. If you're continuing that run, [skip to the smoke compile](#4-two-layer-smoke-compile).

| Test | Result |
| --- | --- |
| `test_mistral4_static_fp8_checkpoint` | Synthetic FP8 checkpoint loading passed |
| `test_mistral4_hf_qeff_ort_prefill_decode` | Hugging Face, QEfficient and ONNX Runtime agreed on prefill and decode |

These tests use a tiny model. Loading the published 119B checkpoint, compiling for AI100 Ultra and measuring throughput remain unverified.

**Pytest deletes its entire `QEFF_HOME` at startup and shutdown.** For a rerun, use the temporary override below from the repository root. The logs stay outside the test cache.

```bash
set -o pipefail
logs="$HOME/mistral4-logs"
mkdir -p "$logs"

test_home=$(mktemp -d) &&
    QEFF_HOME="$test_home" python -m pytest -q tests/unit_test/models/test_model_quickcheck.py -k mistral4 -x 2>&1 |
    tee "$logs/tests.log"
```

## 4. Two-layer smoke compile

Run this block from the repository root (`cd ~/efficient-transformers` for the server checkout) with the virtualenv active and both cache paths set. Choose four available device IDs on one Ultra. This step can download the full checkpoint. To reuse a local copy, set `model` to the directory containing `model.safetensors.index.json` and the processor files.

```bash
set -o pipefail
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_DEACTIVATE_ASYNC_LOAD=1
devices=(0 1 2 3)
model=mistralai/Mistral-Small-4-119B-2603
example=examples/image_text_to_text/models/mistral_vision/mistral4_example.py
logs="$HOME/mistral4-logs"
mkdir -p "$logs"

python -u "$example" --model "$model" --device-ids "${devices[@]}" \
    --smoke-compile 2>&1 | tee "$logs/smoke.log"
```

Warnings about unused layers are expected. Look for `Compiled QPCs` and a successful exit. If the compile fails, stop and share `~/mistral4-logs/smoke.log`.

## 5. Full benchmark

In the same shell, compile all 36 layers and generate 128 tokens.

```bash
python -u "$example" --model "$model" --device-ids "${devices[@]}" 2>&1 | tee "$logs/full.log"
```

The text benchmark uses batch 1, 32-token prefill chunks, a 4096-token context and FP16 cache. It requests MXFP6 for matrix multiplication. Check the compiler memory report to see whether the routed expert weights fit.

**Share the first failing log**, or send the generated text, `Prefill` and `Decode` lines, QPC paths and compiler memory report from the full run.
