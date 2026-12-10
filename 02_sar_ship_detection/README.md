# 02 · Detecção de navios em SAR (CA-CFAR)

```bash
python 02_sar_ship_detection/run_detection.py \
    --scene outputs/01_preprocessing/<cena>_sigma0_masked.tif \
    --truth datasets/synthetic/truth_sar_targets.csv     # opcional: avaliação
```

## Algoritmo

1. **Estimativa do clutter:** média numa janela de treino 41×41 menos a janela de
   guarda 15×15, que exclui o próprio navio. Calculada com filtros de caixa, o
   custo é O(N) e não depende do tamanho da janela. A terra (NaN) fica fora das
   estatísticas.
2. **Limiar:** para clutter com distribuição gama e ENL looks,
   `I > μ · T(Pfa, ENL)`, com `T = Γ⁻¹(1 − Pfa; ENL, 1/ENL)`. Com Pfa = 1e-7 e
   ENL = 4,4, T ≈ 5,65. Também há o modo `gaussian` (μ + kσ), para comparação.
3. **Pós-processamento:** fechamento morfológico, componentes conexos com
   8 vizinhos e, por alvo, centróide ponderado pela intensidade,
   comprimento/largura por PCA (`L = √(12·λ)`), orientação, pico (dB) e SCR.
4. **Filtros:** número de pixels e comprimento entre 15 e 450 m.

## Saídas (`outputs/02_detection/`)

`sar_detections.gpkg/.csv`, `cfar_mask.tif`, `detections_quicklook.png` e
`evaluation.json` (TP/FP/FN, precisão, revocação, F1 e erros de posição e
comprimento, com associação húngara a até 150 m).

## Parâmetros (`config.yaml → detection`)

| Parâmetro | Efeito |
|-----------|--------|
| `pfa` | menor = menos falsos alarmes, perde alvos fracos |
| `guard_window` | deve ser maior que o maior navio em pixels (15 px × 25 m = 375 m) |
| `train_window` | maior = estimativa mais estável, pior em mar heterogêneo |
| `min_length_m` | descarta speckle isolado |
