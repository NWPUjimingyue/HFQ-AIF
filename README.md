# HFQ-AIF

Simulation and figure code for the manuscript

> M. Ji, D. Zhao, Q. Pan, *Traffic breakdown in urban road networks with higher-order capacity coupling: Hypergraph fluid-queue theory and active-inference control*.

The repository contains the hypergraph fluid-queue (HFQ) model, a signalized-grid simulator, the active-inference (AIF) signal and metering controller with its baselines, and the stored results behind every figure and table.

## Contents

| Folder | Content |
|---|---|
| `code/` | models, controllers, experiments and analysis scripts |
| `code/out/` | stored results used in the manuscript |
| `figures/` | figure sources (TikZ/PGFPlots and matplotlib) and their data tables in `figures/pgfdata/` |

| Script in `code/` | Purpose |
|---|---|
| `hgcore.py` | stochastic HFQ model on hypergraphs |
| `hgreal.py`, `realnet.py` | HFQ model on real networks, user-equilibrium assignment |
| `gridsim.py`, `realgrid.py` | signalized grid with synthetic and with recorded demand |
| `controllers.py` | Bayes filter, FT, MP, MPC and AIF |
| `baselines2.py` | MPC-abs, CC-MPC and PI (class names `MPCabs`, `CCMPC`, `PIMP`) |
| `marl.py` | MARL baseline |

## Requirements

Python 3.11 or later and a LaTeX installation with PGFPlots and `txfonts` for the figures.

```
pip install -r requirements.txt
```

## Figures and tables from the stored results

Run in `figures/`:

```
export PYTHONPATH=../code:.
python export_pgfdata.py                     # data of Figs. 2, 4, 5, 7 and 8
pdflatex fig01_schematic.tex                 # same for fig02, fig04, fig05, fig07 and fig08
python fig03_isomf.py . ../code/out
python fig06_grid.py . ../code/out
python fig09_realnet.py . ../code/out
```

Run in `code/`:

```
python make_table3.py                        # Table 3
python text_numbers.py out                   # numbers quoted in Section 6
```

## Experiments

Run in `code/`. Results are written to `out/` and replace the stored files.

```
# theory (Section 6.2)
python theory_numerics.py; python theory_aif.py; python lpcheck.py
# hypergraph simulations (Sections 6.3 and 6.4)
python exp_snap.py
python exp_hyper.py H1 H1c H2; python exp_hyper_extra.py; python exp_fss.py
python exp_conserved.py; python exp_conserved.py 0.15 0.45
# tuning on the validation seeds 100-103
for c in FT MP AIF AIFx AIFy MPC MPCx; do python tune2.py $c; done
# signalized grid (Sections 6.5 to 6.7)
for F in F1 F2 F3; do PRESS=1 MARLNET=out/marl_net_v3.pkl python exp_final2.py $F FT,MP,MPC,MARL,AIF _a; done
python exp_final2.py F4; python exp_final2.py F5
python exp_box.py; python exp_interact.py; python exp_e6b.py; python analyze_e6b.py
python exp_rev.py out/rev_test0.pkl new.pkl  # repeats the jobs stored in a result file
python exp_rev.py out/rev_fold0.pkl new.pkl  # set-point at the fold of the HFQ model, no tuning
# real networks and recorded demand (Section 6.8)
for n in Friedrichshain Prenzlauerberg Tiergarten Mitte; do python exp_real.py det $n; python exp_real.py stoch $n; done
for d in Jinan Jinan2500 Jinan2000; do python exp_realdemand.py ramp $d; done
python exp_jinan_rev.py 0; python exp_jinan_rev.py 1
python exp_jinan_rev.py 0 CCMPC; python exp_jinan_rev.py 1 CCMPC
```

## Public data

The real-network experiments need two public data sets, which are not included here.

```
git clone https://github.com/bstabler/TransportationNetworks    # Berlin networks
git clone https://github.com/LiangZhang1996/Advanced_XLight     # Jinan demand (data/Jinan)
export TNTP=/path/to/TransportationNetworks
export TSC_DATA=/path/to/Advanced_XLight/data
```

We thank the Transportation Networks for Research Core Team and the authors of the Berlin networks, CoLight and Advanced-XLight for releasing these data.

## Contact

Dan Zhao, dan.zhao@pik-potsdam.de
