```bash
if [[ -d "$HOME/efficient-transformers/.git" ]]; then
    cd "$HOME/efficient-transformers" &&
        git fetch origin &&
        git switch feat/mistral-small-4-119b &&
        git pull --ff-only
else
    git clone -b feat/mistral-small-4-119b https://github.com/Nouman945/efficient-transformers.git "$HOME/efficient-transformers" &&
        cd "$HOME/efficient-transformers"
fi
```

```bash
/opt/qti-aic/tools/qaic-version-util --all
/opt/qti-aic/tools/qaic-util -q
```

```bash
if [[ ${UPGRADE_QAIC_SDK:-} == 1.23.4.0 ]]; then
    sdk_dir=/path/to/extracted-sdks
    (cd "$sdk_dir/qaic-platform-sdk-1.23.4.0/x86_64/deb" && sudo ./uninstall.sh && sync &&
        sudo ./install.sh --auto_upgrade_sbl --ecc enable --setup_mdp all) &&
    (cd "$sdk_dir/qaic-apps-1.23.4.0/x86_64/deb" && sudo ./uninstall.sh && sudo ./install.sh) &&
    /opt/qti-aic/tools/qaic-version-util --all &&
    /opt/qti-aic/tools/qaic-util -q
fi
```

```bash
cd "$HOME/efficient-transformers" &&
    source /path/to/venv/bin/activate &&
    python -m pip install -e '.[test]'

export HF_HUB_CACHE=/path/to/huggingface/hub
export QEFF_HOME=/path/to/qeff/mistral4
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_DEACTIVATE_ASYNC_LOAD=1
mkdir -p "$HF_HUB_CACHE" "$QEFF_HOME"
free -h
df -h "$HF_HUB_CACHE" "$QEFF_HOME"
```

```bash
set -o pipefail
logs="$HOME/mistral4-logs"
mkdir -p "$logs" &&
    test_home=$(mktemp -d) &&
    QEFF_HOME="$test_home" python -m pytest -q tests/unit_test/models/test_model_quickcheck.py -k mistral4 -x 2>&1 |
    tee "$logs/tests.log"
```

```bash
set -o pipefail
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_DEACTIVATE_ASYNC_LOAD=1
devices=(0 1 2 3)
model=mistralai/Mistral-Small-4-119B-2603
example=examples/image_text_to_text/models/mistral_vision/mistral4_example.py
logs="$HOME/mistral4-logs"
mkdir -p "$logs" &&
    python -u "$example" --model "$model" --device-ids "${devices[@]}" \
        --smoke-compile 2>&1 | tee "$logs/smoke.log"
```

```bash
python -u "$example" --model "$model" --device-ids "${devices[@]}" 2>&1 | tee "$logs/full.log"
```
