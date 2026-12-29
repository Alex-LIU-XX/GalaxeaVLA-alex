# G0.5 base × Task9 World-Model LoRA-GRPO Viewer

Static self-contained visualization of the G0.5 base RL run:
- **训练全流程**: 7-step pipeline (LIBERO task9 prompts → cached prompt embeddings → G0.5 base + LoRA → G=8 AR candidates with 18-token right_control grammar → frozen task9 v3.3 WM reward → GRPO + adaptive KL → validation/closed-loop), prompt gallery, full hyperparameters and formulas.
- **训练曲线 & 单步拆解**: 10k reward/KL/grad/lr curves, validation history, interactive step explorer showing prompt image, 8 candidate WM rewards/advantages and step metrics.
- **GPU 优化**: baseline vs optimized step/sample time, GPU util mean/P90, power, peak memory, stage breakdown, negative results.
- **闭环测试**: held-out init 20–39 × 20 trials for base / zero-init LoRA control / RL final / RL best; success rate, steps, per-trial details, negative-result analysis.
- **报告与产物**: raw reports/configs and artifact paths.

## Open
```bash
cd /root/workspace/GalaxeaVLA
bash scripts/serve_g05_base_rl_viewer.sh 8772
# http://127.0.0.1:8772/index.html
```

## Rebuild
```bash
cd /root/workspace/GalaxeaVLA
.venv/bin/python tools/build_g05_base_rl_viewer.py
```
