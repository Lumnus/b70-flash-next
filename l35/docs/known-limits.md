# Known limits

1. **Sparse output differs between cold and warm prefix cache.** On the sparse presets (Qwen3.8-Flash-Next S8-8 and S16-8, and every Qwen4-35B-A3B sparse preset) a prompt answered from a warm prefix cache can read differently from the same prompt answered cold, and two cold runs can differ too. `VLLM_XPU_TOPK_DETERMINISTIC=1` makes sparse answers repeatable at the cost of the top-k step. Dense presets are not affected.
2. **S16-8 with the vision tower on the card holds about 120,000 fewer KV tokens** than `qfn4-l35s16d-8h`, which keeps the tower on the CPU. The default preset moves the tower onto the cards after two image requests; use `qfn4-l35s16d-8h` when you serve many concurrent long prompts with images.
3. **Single-card QFN is slow and a demo.** `qfn1-l35d8d-8` runs the model on one card with the cold experts in host RAM: about 12 tok/s on prose and 24 on code at one stream and a 65,536-token context.
4. **`reasoning_effort: ultra` is not accepted on the Qwen4 presets.** The other seven values answer.
5. **Do not poll the GPUs at a high rate on a serving host.** `xpu-smi` or Level Zero sysman queries at 1 Hz during long decodes have coincided with engine wedges. Keep monitoring to a slow interval, or off, on the hosts that serve.
