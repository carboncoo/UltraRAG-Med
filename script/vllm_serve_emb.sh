#!/bin/bash

# CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server \
#     --served-model-name minicpm-embedding \
#     --model openbmb/MiniCPM-Embedding-Light \
#     --trust-remote-code \
#     --host 127.0.0.1 \
#     --port 65502 \
#     --task embed \
#     --gpu-memory-utilization 0.9


CUDA_VISIBLE_DEVICES=4 python -m vllm.entrypoints.openai.api_server \
    --served-model-name qwen3-vl-embedding \
    --model Qwen/Qwen3-VL-Embedding-2B \
    --trust-remote-code \
    --host 127.0.0.1 \
    --port 65507 \
    --runner pooling \
    --gpu-memory-utilization 0.9