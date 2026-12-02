# Methods and interpretation

## Experimental design

The blade study used a two-level factorial design with four factors: blade length, chord, thickness, and twist. The 16 combinations are labelled D01–D16 in the measurement workbook. Additional design iterations were explored during the broader project, but the published analysis here uses the workbook sheets.

## Data and units

The source workbook is `data/measurements.xlsx`. The scripts read each sheet, derive electrical power from measured voltage and load resistance, and report resistance in Ω and power in W and mW. Input voltage and voltage standard deviation are in mV. Check individual sheet headings before reusing the scripts with another workbook.

## Two complementary estimates

`analyse_all_blades.py` uses PCHIP interpolation over the measured resistance range and bootstraps the peak. PCHIP reproduces measured points closely; an R² of 1 at those points is therefore not evidence of a predictive physical model.

`analyse_theoretical_fit.py` fits the maximum-power-transfer form `P(R) = A R / (R + r)^2`. The default fit is unweighted, while estimated error bars are displayed and a weighted option is available. Its fitted `r` is an effective model parameter, not a separately measured internal resistance. The source summary CSV reports D08 at 32.2698 mW fitted peak, 0.7730 mW bootstrap uncertainty, and R² 0.8831 for six measurement points.

## Limits

The workbook contains a small number of load points per blade. Bootstrap results depend on the assumed measurement errors and chosen model. The peak power comparison does not establish aerodynamic efficiency, performance under other wind speeds, or manufacturing repeatability. The scripts should be run with the original measurement workbook; generated summary CSVs alone are not sufficient to redo the analysis.
