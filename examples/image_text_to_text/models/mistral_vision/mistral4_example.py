# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

"""Compile Mistral Small 4 and measure batch-one greedy decoding on Cloud AI 100 Ultra."""

import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoConfig, AutoProcessor

from QEfficient import QEFFAutoModelForImageTextToText


def prepare_inputs(args, config):
    processor = AutoProcessor.from_pretrained(args.model)
    content = [{"type": "text", "text": args.prompt}]
    image = None
    if args.image:
        size = config.vision_config.image_size
        with Image.open(args.image) as source:
            image = source.convert("RGB").resize((size, size))
        content.insert(0, {"type": "image"})

    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="none",
    )
    encoded = processor(text=prompt, images=image, return_tensors="pt", add_special_tokens=False)
    inputs = {key: encoded[key] for key in ("input_ids", "attention_mask")}
    expected_tokens = 0
    if image is not None:
        inputs["pixel_values"] = encoded["pixel_values"]
        expected_tokens = (size // (config.vision_config.patch_size * config.spatial_merge_size)) ** 2
    if (inputs["input_ids"] == config.image_token_index).sum().item() != expected_tokens:
        raise ValueError("The number of image placeholders must match the projected Pixtral patch count.")
    return processor.tokenizer, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mistralai/Mistral-Small-4-119B-2603", help="Hub ID or checkpoint directory")
    parser.add_argument("--device-ids", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--prefill-seq-len", type=int, default=32)
    parser.add_argument("--ctx-len", type=int, default=4096)
    parser.add_argument("--generation-len", type=int, default=128)
    parser.add_argument("--prompt", default="Explain why the sky appears blue in three short sentences.")
    parser.add_argument("--image", type=Path, help="Also compile and run the Pixtral encoder for one local image")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compile-only", action="store_true")
    mode.add_argument("--smoke-compile", action="store_true", help="Compile just two decoder layers without generation")
    args = parser.parse_args()

    if min(args.device_ids) < 0 or len(set(args.device_ids)) != len(args.device_ids):
        parser.error("Device IDs must be distinct nonnegative integers.")
    if args.prefill_seq_len < 2 or args.ctx_len < args.prefill_seq_len or args.ctx_len % args.prefill_seq_len:
        parser.error("Use a positive context length divisible by a prefill length of at least two.")
    if args.generation_len < 2:
        parser.error("At least two tokens are required to measure decode speed.")

    config = AutoConfig.from_pretrained(args.model)
    if config.model_type != "mistral3" or config.text_config.model_type != "mistral4":
        parser.error("Expected a Mistral3 multimodal checkpoint with a Mistral4 decoder.")
    if args.smoke_compile:
        config.text_config.num_hidden_layers = 2
        print("Checking compilation with two decoder layers. Unused checkpoint layers are expected.")
    tokenizer, inputs = prepare_inputs(args, config)
    prompt_len = inputs["input_ids"].shape[1]
    if prompt_len + args.generation_len > args.ctx_len or args.ctx_len > config.text_config.max_position_embeddings:
        parser.error(f"Check context capacity for {prompt_len} prompt tokens and {args.generation_len} new tokens.")

    model = QEFFAutoModelForImageTextToText.from_pretrained(
        args.model, config=config, kv_offload=True, dtype=torch.float16, low_cpu_mem_usage=True
    )
    # Keep the decoder's retained vision input minimal for text-only requests.
    vision_options = {"skip_vision": True, "vision_size": 1} if args.image is None else {}
    model.compile(
        batch_size=1,
        prefill_seq_len=args.prefill_seq_len,
        ctx_len=args.ctx_len,
        num_devices=len(args.device_ids),
        num_cores=16,
        aic_enable_depth_first=True,
        mxfp6_matmul=True,
        mxint8_kv_cache=False,
        use_onnx_subfunctions=False,
        offload_pt_weights=True,
        **vision_options,
    )
    print(f"Compiled QPCs {model.qpc_paths}")
    if args.compile_only or args.smoke_compile:
        return

    result = model.generate(inputs=inputs, device_ids=args.device_ids, generation_len=args.generation_len)
    # The first token comes from prefill. Only the remaining steps are timed by the decode loop.
    metrics = result.perf_metrics
    decode_seconds = metrics.total_time - metrics.prefill_time
    decode_tokens = args.generation_len - 1
    tokens = result.generated_ids[0, : args.generation_len].tolist()
    if tokenizer.eos_token_id in tokens:
        tokens = tokens[: tokens.index(tokenizer.eos_token_id)]
    print(tokenizer.decode(tokens, skip_special_tokens=True))
    print(f"Prefill {prompt_len} tokens in {metrics.prefill_time:.3f} s")
    print(f"Decode {decode_tokens} steps in {decode_seconds:.3f} s ({decode_tokens / decode_seconds:.2f} tokens/s)")


if __name__ == "__main__":
    main()
