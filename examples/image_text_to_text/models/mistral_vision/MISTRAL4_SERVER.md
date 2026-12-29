# Run Mistral Small 4 on AI100 Ultra

Use Bash on a server with the QAIC SDK installed. Run each step in the same shell and stop at the first failure.

## 1. Check out the branch

For a fresh checkout, run the commands below. If you already cloned the fork, run `git fetch origin`, `git switch feat/mistral-small-4-119b` and `git pull --ff-only` from the repository root instead.

```bash
git clone -b feat/mistral-small-4-119b https://github.com/Nouman945/efficient-transformers.git
cd efficient-transformers
```

## 2. Prepare the server

Replace the three paths with your virtualenv and cache locations. The full run expands FP8 weights to FP16 and needs **about 239 GB of host RAM for weights alone**. Allow extra RAM for compilation and disk space for the checkpoint, ONNX files and QPCs.

```bash
source /path/to/venv/bin/activate
export HF_HUB_CACHE=/path/to/huggingface/hub
export QEFF_HOME=/path/to/qeff/mistral4
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_DEACTIVATE_ASYNC_LOAD=1
mkdir -p "$HF_HUB_CACHE" "$QEFF_HOME/logs"
free -h
df -h "$HF_HUB_CACHE" "$QEFF_HOME"
/opt/qti-aic/tools/qaic-util -q
python -m pip install -e '.[test]'
```

## 3. Test, compile and benchmark

Set `devices` to four available IDs on one Ultra. For an existing local checkpoint, set `model` to the directory containing `model.safetensors.index.json` and the processor files.

```bash
set -o pipefail
devices=(0 1 2 3)
model=mistralai/Mistral-Small-4-119B-2603
example=examples/image_text_to_text/models/mistral_vision/mistral4_example.py
logs="$QEFF_HOME/logs"

# Both CPU tests should pass without downloading the model.
python -m pytest -q tests/unit_test/models/test_model_quickcheck.py -k mistral4 -x 2>&1 | tee "$logs/tests.log" &&

# Compile two layers. This can download the full checkpoint. Unused layer warnings are expected.
python -u "$example" --model "$model" --device-ids "${devices[@]}" --smoke-compile 2>&1 | tee "$logs/smoke.log" &&

# Compile all 36 layers and generate 128 tokens.
python -u "$example" --model "$model" --device-ids "${devices[@]}" 2>&1 | tee "$logs/full.log"
```

The text benchmark uses batch 1, 32-token prefill chunks, a 4096-token context and FP16 cache. It requests MXFP6 for matrix multiplication. Check the compiler memory report to see whether the routed expert weights fit.

**Share the first failing log**, or send the generated text, `Prefill` and `Decode` lines, QPC paths and compiler memory report from the full run.
