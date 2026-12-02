# Micro wind turbine: blade design and power analysis

An undergraduate physics project comparing 16 blade configurations in a four-factor, two-level design. This repository contains the measured electrical data, Python analysis, and selected results. The original course folder was not modified.

## Key result

Design **D08** gave the highest fitted peak electrical power in the analysed set. The unweighted maximum-power-transfer fit gives **32.27 ± 0.77 mW** at an effective load of **7.12 ± 0.65 Ω** (bootstrap uncertainty reported by the analysis). The largest directly measured point is **32.47 mW at 8 Ω**. These are electrical outputs under the experiment's conditions, not turbine efficiency or a general performance guarantee.

![Comparison of fitted peak power](results/peak_comparison_model.png)

## Reproduce

Requires Python 3.10+ and the packages in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python src/analyse_all_blades.py data/measurements.xlsx --output build/pchip
python src/analyse_theoretical_fit.py data/measurements.xlsx --output build/model
```

The first command uses shape-preserving PCHIP interpolation and bootstrap resampling. The second fits `P(R) = A R / (R + r)^2`; the published model summary uses the script's default unweighted fit. `plot_power_resistance.py` is an additional single-sheet fitting and plotting workflow. Outputs are written to `build/`, which is ignored by Git.

## Repository map

- `data/measurements.xlsx`: source measurement workbook, retaining the blade sheet identifiers.
- `src/`: analysis scripts copied from the course project; their command-line paths work from this repository.
- `results/`: selected published CSV summaries and figures. Regeneration may differ slightly with library versions.
- `docs/methods.md`: design, units, uncertainty, and interpretation notes.

## Scope

The repository focuses on numerical analysis. SolidWorks parts, videos, third-party papers, duplicate archives, and full sets of generated plots are excluded from this public package. CAD design was part of the broader project, but the CAD model is not required to reproduce these numerical results.

## Attribution

Analysis and project work: Zephyr Huang. This was completed as part of Imperial College London's first-year physics summer project. No licence is granted for reuse beyond rights provided by GitHub's terms; contact the author for reuse permissions.
