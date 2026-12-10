# Notebooks

O projeto inteiro em Jupyter, um notebook por etapa. Os algoritmos estão
escritos **nas próprias células**, com explicação e figuras. No fim de cada
notebook, uma célula confere se o resultado é idêntico ao dos módulos `.py`
usados pelo pipeline e pelos testes.

| Notebook | Conteúdo |
|---|---|
| `00_dados_sinteticos` | gera e explora o cenário de teste (SAR + AIS + verdade de campo) |
| `01_preprocessamento_sentinel1` | speckle gama, ENL, máscara de terra, filtro de Lee |
| `02_deteccao_navios_cfar` | CA-CFAR passo a passo, Pfa empírico, galeria de alvos, avaliação, sensibilidade |
| `03_integracao_ais` | padronização, limpeza regra a regra, interpolação em t0, associação húngara, dark vessels |
| `04_trajetorias_eventos` | cinemática, segmentação, média circular, giros, paradas, loitering, lacunas, encontros |
| `05_comparacao_erdas` | métricas ERDAS × Python (com modo DEMO sem ERDAS) — opcional |
| `06_postgis` | carga, `LINESTRINGM`, CPA, consultas espaciais — opcional, precisa do banco |
| `07_dashboard` | painel interativo: mapa folium, filtros ipywidgets, replay animado, perfis |

Rode em ordem (00 → 04; depois 07). Cada notebook grava em `outputs/` os
mesmos arquivos que os scripts geram, então dá para misturar notebook e linha
de comando.

```bash
pip install -r requirements.txt
jupyter lab notebooks/
```

Para executar todos de uma vez, sem abrir o Jupyter:

```bash
make notebooks
```

Para transformar o dashboard num app web (sem código à mostra):

```bash
pip install voila
voila notebooks/07_dashboard.ipynb
```

Mapas de fundo: o folium usa **OpenStreetMap**, que não exige chave. Os mapas
CARTO passaram a exigir uma chave de API gratuita. O replay animado usa a
própria máscara de terra como fundo, então funciona offline.
