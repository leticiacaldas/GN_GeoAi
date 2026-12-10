# 05 · Experimentos com ERDAS IMAGINE

O ERDAS IMAGINE é software proprietário, então este módulo **não é necessário
para rodar o pipeline**. Ele documenta um protocolo para comparar o ERDAS com a
implementação aberta em Python e traz o script que calcula as métricas.

> Os nomes de menus e operadores mudam entre versões do ERDAS. Use os passos
> abaixo como roteiro e registre no log o caminho exato que você usou.

## Objetivo

Responder com números: *o pipeline Python reproduz o que uma ferramenta
comercial consolidada entrega?* Onde não reproduz, por quê?

## Experimentos

| ID | Pergunta | ERDAS (exportar como GeoTIFF/.img/.shp) | Python | Métricas |
|----|----------|-----------------------------------------|--------|----------|
| E1 | Filtros de speckle equivalentes? | Radar → Speckle Suppression: Lee, Frost, Gamma-MAP (janelas 3, 5, 7) | `s1_preprocess.lee_filter` | bias e RMSE (dB), r de Pearson, ENL no mar, preservação de bordas |
| E2 | Os alvos detectados coincidem? | Spatial Model: média/desvio focal em anel → limiar → máscara → vetorização | `cfar_detector.ca_cfar` | IoU das máscaras, F1 de concordância, deslocamento médio (m) |
| E3 | Efeito da máscara de terra | Máscara a partir de linha de costa (AOI/Vector) com buffer | `s1_preprocess.land_mask` | nº de falsos alvos costeiros com e sem buffer |
| E4 | Sensibilidade ao limiar | Repetir E2 variando o fator de limiar | `pfa` em `config.yaml` | curva detecções × limiar; F1 contra a verdade sintética |

### Roteiro sugerido no ERDAS

1. **Importar** a cena: `outputs/01_preprocessing/*_sigma0_masked.tif`. Use a
   mesma entrada do Python para que só o algoritmo varie.
2. **E1:** aplique o filtro de speckle e exporte em GeoTIFF, por exemplo
   `datasets/raw/erdas_lee5.tif`.
3. **E2:** no Spatial Model Editor, monte:
   - estatística focal (média) com janela externa 41×41 e janela de guarda 15×15;
   - média do anel = (soma_41 − soma_15) / (n_41 − n_15);
   - limiar = média do anel × T. O Python usa T ≈ 5,65 para Pfa = 1e-7 e ENL = 4,4
     (`cfar_threshold_factor`);
   - pixel > limiar → 1, senão 0. Exporte a máscara e, opcionalmente, os polígonos.
4. Rode as comparações:

```bash
python 05_erdas_experiments/compare_with_erdas.py raster --python outputs/01_preprocessing/<cena>_db_lee.tif --erdas datasets/raw/erdas_lee5.tif --db
python 05_erdas_experiments/compare_with_erdas.py mask --python outputs/02_detection/cfar_mask.tif --erdas datasets/raw/erdas_mask.tif
python 05_erdas_experiments/compare_with_erdas.py detections --python outputs/02_detection/sar_detections.gpkg --erdas datasets/raw/erdas_targets.shp
```

Sem o ERDAS à mão, `python 05_erdas_experiments/compare_with_erdas.py demo`
testa as métricas comparando dois filtros Python.

5. Registre cada execução em `experiment_log.csv`, com versão do software,
   parâmetros, tempo de processamento e métricas.

## Como interpretar

- **ENL maior** = mais suavização. Compare sempre com a **preservação de bordas**:
  um filtro que só borra a imagem ganha ENL e perde alvos.
- **bias ≠ 0 dB** costuma indicar calibração diferente (sigma0 × beta0 × gamma0)
  ou dados em escalas diferentes (linear × dB). Confirme as unidades antes de concluir.
- **F1 de concordância < 1** em E2: analise os alvos "só ERDAS" e "só Python".
  Em geral a causa está no tratamento das bordas da cena e da costa ou na
  conectividade (4 × 8 vizinhos) da vetorização.
