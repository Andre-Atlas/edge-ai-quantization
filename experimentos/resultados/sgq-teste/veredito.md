# Veredito do teste congelado do SGQ (H5, H6)

- Qwen/Qwen3-4B B3.0: Q=0.83119 (IC 0.82294–0.83948), GPTQ-fp32 Q=0.87535, dNLL=0.05176 (IC 0.04251–0.06108), redução de L=-35.4%, tempo SGQ 2385s (2.41x do GPTQ-fp32) → contrário
- Qwen/Qwen3-4B B3.5: Q=0.92665 (IC 0.92107–0.93239), GPTQ-fp32 Q=0.87535, dNLL=-0.05695 (IC -0.06524–-0.04851), redução de L=41.2%, tempo SGQ 2365s (2.39x do GPTQ-fp32) → secundário
- meta-llama/Llama-3.2-3B B3.0: Q=0.07423 (IC 0.05139–0.10664), GPTQ-fp32 Q=0.00577, dNLL=-2.55389 (IC -2.88849–-2.22511), redução de L=6.9%, tempo SGQ 1649s (2.35x do GPTQ-fp32) → indeterminado
- meta-llama/Llama-3.2-3B B3.5: Q=0.1066 (IC 0.07592–0.1486), GPTQ-fp32 Q=0.00577, dNLL=-2.9158 (IC -3.23876–-2.59413), redução de L=10.1%, tempo SGQ 1640s (2.33x do GPTQ-fp32) → secundário
- HuggingFaceTB/SmolLM3-3B B3.0: Q=0.76863 (IC 0.76269–0.7743), GPTQ-fp32 Q=0.83149, dNLL=0.07861 (IC 0.0736–0.08369), redução de L=-37.3%, tempo SGQ 1912s (2.32x do GPTQ-fp32) → contrário
- HuggingFaceTB/SmolLM3-3B B3.5: Q=0.86967 (IC 0.86532–0.87396), GPTQ-fp32 Q=0.83149, dNLL=-0.0449 (IC -0.04934–-0.04039), redução de L=22.7%, tempo SGQ 1913s (2.32x do GPTQ-fp32) → secundário

**H5: refutada** (0 sim, 2 contrário, de 3).
**H6: refutada** (0 dentro de 1,5x, 3 acima). Pico de memória não comparado aqui.
