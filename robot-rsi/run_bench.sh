#!/bin/sh
# plain mode one model at a time (clean speed), then thinking mode two at a time
P="mlx-community"
for m in gemma-4-e4b-it-4bit Qwen3.5-2B-4bit MiniCPM5-2B-chat-mlx-4bit LFM3-1.7B-OptiQ-4bit Qwen3.5-4B-4bit; do
  python3 bench_models.py gen $P/$m runs/bench/plain_$m.jsonl; done
echo PLAIN_DONE
printf '%s\n' gemma-4-e4b-it-4bit Qwen3.5-2B-4bit MiniCPM5-2B-chat-mlx-4bit LFM3-1.7B-OptiQ-4bit Qwen3.5-4B-4bit |
  xargs -P 1 -I{} python3 bench_models.py gen $P/{} runs/bench/think_{}.jsonl --think --max-tokens 8000 --n 4
echo ALL_DONE
