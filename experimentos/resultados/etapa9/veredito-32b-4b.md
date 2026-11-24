# Qwen2.5-32B GPTQ+ (seqact) 4 bits, grupo 64 = 4,5 bits por peso (adendo v4.4; exploratório)

- PPL: 32B bf16 4.52090; 32B GPTQ+ 4 bits 4.81337
- **Q contra o 32B bf16 = 0.9392 (IC95% 0.9237–0.9536)**

- ΔNLL 32B-4b − 32B bf16 (~65 GB) (PPL 4.5209): +0.06269 (IC95% +0.04749 a +0.07941)
- ΔNLL 32B-4b − 72B GPTQ+ 3 bits (~30 GB) (PPL 4.3879): +0.09254 (IC95% +0.06730 a +0.11809)
- ΔNLL 32B-4b − 72B GPTQ-fp32 3 bits (~30 GB) (PPL 4.4477): +0.07901 (IC95% +0.05298 a +0.10508)
- ΔNLL 32B-4b − 32B GPTQ-fp32 3 bits (~14 GB) (PPL 5.8509): -0.19520 (IC95% -0.23772 a -0.15864)

- Velocidade 32B GPTQ+ 4 bits: não medida (ver log; abortada ou não executada)
- Velocidade 32B GPTQ-fp32 3 bits: pesos 14.63 GB; decodificação 18.22 ± 0.09 tok/s; prefill 279.1 tok/s; pico MLX 15.32 GB; disponível mínimo 3.10 GB; swap 2.09 → 2.03 GB

## Nota sobre a velocidade do 4 bits (24/11/2026, 03h43; ver `logs/etapa9c.log`, linhas 88–107)
- O modelo carregou: o mlx-lm acusou 17.763 MiB (18,63 GB) contra o máximo recomendado da GPU de 18.186 MiB (19,07 GB).
- Na primeira passada do prompt de 512 tokens, o Metal falhou com `kIOGPUCommandBufferCallbackErrorOutOfMemory`. A trava de 1,0 GB do sistema não disparou, porque o limite atingido foi o da GPU, não o da RAM.
- Resultado registrado (regra do protocolo v4.4, §2): **não roda na configuração padrão da máquina**. A referência a 3 bits mediu 20,4 GB disponíveis no início, logo antes.
- Leitura (§3): Q = 0,939 < 0,95, e a velocidade não foi medida. Fica registrado como **limite**: o 32B a 4 bits com grupo 64 não é utilizável nos 24 GB sem ajuste.
