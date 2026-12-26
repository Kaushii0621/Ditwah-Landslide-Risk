# Cyclone Ditwah Landslide Risk Assessment — Final Quantitative Report

- **Risk map used for exposure analysis:** `data\processed\day12_full_risk_prob_map.tif` (Day 12 Full (+ Ditwah Rainfall, 35 feats))
- **Study districts analyzed:** 7 (Kandy District, Badulla District, Nuwara Eliya District, Kegalle District, Matale District, Monaragala District, Kurunegala District)
- **Road segmentation resolution:** <= 90 m (UTM Zone 44N, `EPSG:32644`)
- **Thresholds:** High (`>= 0.50`), Very High (`>= 0.75`)

## 1. Totals Across All Analyzed Districts

- **All vehicular roads exposed (>= 0.50):** 2,606.4 / 43,129.8 km (6.0%)
- **Major corridors exposed (>= 0.50):** 738.0 / 9,236.7 km (8.0%)
- **Major corridors in Very High risk (>= 0.75):** 164.2 km
- **Mapped OSM buildings exposed (>= 0.50 / >= 0.75):** 22,089 (2.7%) / 3,256 out of 829,686 buildings

## 2. District Infrastructure Exposure (Day 14)

| district | all_roads_km | all_high_plus_km | all_vhigh_km | all_high_plus_pct | major_roads_km | major_high_plus_km | major_vhigh_km | major_high_plus_pct | buildings_mapped | buildings_high_plus | buildings_vhigh | buildings_high_plus_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kandy District | 5420.6 | 661.4 | 165.5 | 12.2 | 1621.3 | 242.8 | 61.8 | 14.98 | 66449 | 2908 | 370 | 4.38 |
| Badulla District | 6646.7 | 848.9 | 177.1 | 12.77 | 1301.2 | 166.4 | 30.4 | 12.79 | 154691 | 13852 | 2117 | 8.95 |
| Nuwara Eliya District | 4450.1 | 508.8 | 114.9 | 11.43 | 977.0 | 153.1 | 41.1 | 15.67 | 37727 | 2154 | 368 | 5.71 |
| Kegalle District | 3173.1 | 341.8 | 61.2 | 10.77 | 932.8 | 101.1 | 19.1 | 10.84 | 23521 | 1956 | 316 | 8.32 |
| Matale District | 3382.9 | 157.7 | 29.0 | 4.66 | 909.8 | 49.3 | 8.9 | 5.42 | 17928 | 372 | 19 | 2.07 |
| Monaragala District | 4641.4 | 30.2 | 1.2 | 0.65 | 977.9 | 13.3 | 0.6 | 1.36 | 55070 | 190 | 16 | 0.35 |
| Kurunegala District | 15415.0 | 57.6 | 6.8 | 0.37 | 2516.7 | 12.0 | 2.3 | 0.48 | 474300 | 657 | 50 | 0.14 |

## 3. Top 20 Exposed Named Major Roads

| district | road_name | fclass | total_km | high_plus_km | vhigh_km | max_risk |
| --- | --- | --- | --- | --- | --- | --- |
| Kandy District | Kandy-Mahiyanganaya Road | trunk | 60.08 | 25.98 | 10.47 | 0.9459999799728394 |
| Kandy District | Hunnasgiriya - Meemure Road | tertiary | 25.82 | 15.18 | 6.25 | 0.9160000085830688 |
| Badulla District | Passara-Madulsima-Metigahatenne Road | primary | 29.27 | 15.53 | 5.22 | 0.9639999866485596 |
| Nuwara Eliya District | Ragala Road | primary | 17.9 | 11.5 | 5.11 | 0.9480000138282776 |
| Badulla District | Maditale-Pathanawatte-Tannepanguwa-Kiriwehera Road | secondary | 27.84 | 12.89 | 4.94 | 0.9340000152587891 |
| Nuwara Eliya District | Mahaweli Raja Mawatha | primary | 41.79 | 12.82 | 4.74 | 0.9350000023841858 |
| Kandy District | Katugastota-Madawala-Bambarella Road | primary | 27.37 | 9.21 | 4.21 | 0.9150000214576721 |
| Nuwara Eliya District | Nildandahinna - Theripehe Road | tertiary | 12.62 | 7.39 | 3.98 | 0.9509999752044678 |
| Matale District | Matale-Illukkumbura-Pallegama Road | primary | 35.17 | 13.78 | 3.91 | 0.9350000023841858 |
| Kegalle District | Yatiyantota-Punugala-Sea Forth Road | primary | 24.94 | 12.78 | 3.3 | 0.8519999980926514 |
| Nuwara Eliya District | Nuwara Eliya Road | trunk | 32.92 | 8.95 | 3.1 | 0.859000027179718 |
| Kegalle District | Dedugala-Dolosbage Road | primary | 10.94 | 7.16 | 2.93 | 0.8999999761581421 |
| Kegalle District | Aranayake-Ambalakanda Road | secondary | 15.93 | 6.99 | 2.78 | 0.8960000276565552 |
| Nuwara Eliya District | Rupaha Road | secondary | 13.25 | 4.96 | 2.41 | 0.9419999718666077 |
| Kandy District | Bambarabedda Road | tertiary | 6.21 | 5.26 | 2.33 | 0.9139999747276306 |
| Kandy District | Dewahandiya Road | tertiary | 10.34 | 5.49 | 2.26 | 0.9359999895095825 |
| Badulla District | Wellawaya-Ella-Kumbalwela Road | trunk | 16.28 | 6.48 | 2.15 | 0.8370000123977661 |
| Kandy District | Madugalla Road | tertiary | 7.49 | 4.61 | 2.06 | 0.9200000166893005 |
| Kandy District | Nawalapitiya - Seafourth Road | tertiary | 10.37 | 5.24 | 2.0 | 0.8949999809265137 |
| Kandy District | Marassana - Pasgama Road | tertiary | 6.19 | 3.28 | 1.72 | 0.9660000205039978 |

## 4. Day 10 Spatial CV Comparison (Terrain vs Static vs Ditwah Triggers)

| model | suite | n_features | oof_roc_auc | mean_fold_auc | std_fold_auc | pr_auc | brier_score | f1_at_050 | best_thr | f1_at_best_thr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full (35) - Extra Trees | full | 35 | 0.8901 | 0.9089 | 0.0581 | 0.8723 | 0.134 | 0.8122 | 0.44 | 0.8235 |
| Full (35) - Soft Ensemble | full | 35 | 0.8899 | 0.9071 | 0.0602 | 0.8757 | 0.1347 | 0.8021 | 0.35 | 0.8212 |
| Full (35) - RF | full | 35 | 0.8874 | 0.908 | 0.0569 | 0.8718 | 0.1357 | 0.8068 | 0.355 | 0.8216 |
| Terrain + Rainfall (26) - Ensemble | ablation | 26 | 0.8851 | 0.9062 | 0.0584 | 0.8694 | 0.1378 | 0.7993 | 0.36 | 0.8142 |
| Full (35) - XGBoost | full | 35 | 0.8794 | 0.8987 | 0.0676 | 0.8641 | 0.1454 | 0.7878 | 0.35 | 0.8106 |
| Terrain + Static (32) - Ensemble | static | 32 | 0.8785 | 0.8959 | 0.0622 | 0.8602 | 0.1407 | 0.8008 | 0.35 | 0.814 |
| Full (35) - HistGradientBoosting | full | 35 | 0.8782 | 0.8954 | 0.0688 | 0.86 | 0.1482 | 0.7885 | 0.255 | 0.8095 |
| Terrain Only (23) - RF | baseline | 23 | 0.8771 | 0.8969 | 0.0596 | 0.8543 | 0.1405 | 0.8066 | 0.41 | 0.8156 |
| Terrain Only (23) - Ensemble | baseline | 23 | 0.8752 | 0.8961 | 0.0604 | 0.8541 | 0.1422 | 0.8011 | 0.335 | 0.8101 |

## 5. Day 10 District-Level Spatial CV AUC

| district | n_samples | auc_terrain_only_23 | auc_static_32 | auc_full_35 | diff_static_vs_t23 | diff_full_vs_t23 |
| --- | --- | --- | --- | --- | --- | --- |
| Monaragala District | 64 | 0.9766 | 0.9775 | 0.9893 | 0.001 | 0.0127 |
| Kurunegala District | 356 | 0.9811 | 0.9816 | 0.9811 | 0.0005 | -0.0 |
| Badulla District | 2882 | 0.8977 | 0.904 | 0.9193 | 0.0063 | 0.0217 |
| Matale District | 830 | 0.909 | 0.9031 | 0.9148 | -0.0059 | 0.0058 |
| Nuwara Eliya District | 1728 | 0.8418 | 0.8414 | 0.873 | -0.0003 | 0.0313 |
| Kandy District | 2214 | 0.8535 | 0.862 | 0.8718 | 0.0084 | 0.0183 |
| Kegalle District | 350 | 0.8131 | 0.8017 | 0.8133 | -0.0113 | 0.0002 |

## 6. Day 12 District Risk Summary (Day 9 vs Static 32 vs Full 35)

| district | day9_area_sqkm | day9_mean_prob | day9_pct_low | day9_pct_mod | day9_pct_high | day9_pct_vhigh | day9_high_plus_pct | day9_high_plus_sqkm | static_area_sqkm | static_mean_prob | static_pct_low | static_pct_mod | static_pct_high | static_pct_vhigh | static_high_plus_pct | static_high_plus_sqkm | full_area_sqkm | full_mean_prob | full_pct_low | full_pct_mod | full_pct_high | full_pct_vhigh | full_high_plus_pct | full_high_plus_sqkm | diff_full_vs_d9_pp | diff_static_vs_d9_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kandy District | 1932.7 | 0.3261 | 50.59 | 22.79 | 15.9 | 10.72 | 26.62 | 514.5 | 1932.7 | 0.3153 | 53.49 | 20.67 | 14.34 | 11.5 | 25.84 | 499.3 | 1932.7 | 0.3437 | 46.22 | 25.63 | 16.19 | 11.95 | 28.15 | 544.0 | 1.53 | -0.78 |
| Nuwara Eliya District | 1732.3 | 0.3383 | 47.89 | 25.01 | 17.31 | 9.79 | 27.1 | 469.4 | 1732.3 | 0.3092 | 54.44 | 21.49 | 14.14 | 9.93 | 24.07 | 416.9 | 1732.3 | 0.3042 | 53.41 | 24.15 | 14.2 | 8.25 | 22.45 | 388.8 | -4.65 | -3.03 |
| Kegalle District | 1662.1 | 0.3155 | 51.04 | 25.45 | 15.55 | 7.97 | 23.52 | 390.9 | 1662.1 | 0.3063 | 53.77 | 22.82 | 14.51 | 8.91 | 23.42 | 389.2 | 1662.1 | 0.3097 | 50.06 | 27.95 | 16.34 | 5.64 | 21.99 | 365.5 | -1.53 | -0.1 |
| Badulla District | 2874.2 | 0.2656 | 59.59 | 17.09 | 14.1 | 9.22 | 23.32 | 670.5 | 2874.2 | 0.2575 | 61.68 | 16.03 | 12.26 | 10.03 | 22.29 | 640.8 | 2874.2 | 0.2481 | 60.51 | 19.66 | 13.21 | 6.62 | 19.83 | 569.9 | -3.49 | -1.03 |
| Matale District | 2062.5 | 0.2086 | 68.98 | 14.09 | 9.99 | 6.94 | 16.93 | 349.2 | 2062.5 | 0.2062 | 70.02 | 13.02 | 9.12 | 7.84 | 16.96 | 349.9 | 2062.5 | 0.2084 | 67.92 | 15.43 | 10.89 | 5.76 | 16.65 | 343.4 | -0.28 | 0.03 |
| Monaragala District | 5759.4 | 0.0842 | 88.04 | 5.55 | 3.91 | 2.5 | 6.4 | 368.7 | 5759.4 | 0.0843 | 88.13 | 5.61 | 3.53 | 2.74 | 6.27 | 360.9 | 5759.4 | 0.0782 | 88.75 | 6.47 | 3.84 | 0.95 | 4.79 | 275.5 | -1.61 | -0.13 |
| Kurunegala District | 4899.9 | 0.0401 | 94.71 | 2.51 | 1.67 | 1.11 | 2.77 | 136.0 | 4899.9 | 0.0411 | 94.56 | 2.32 | 1.69 | 1.43 | 3.12 | 152.9 | 4899.9 | 0.0417 | 94.92 | 2.45 | 1.85 | 0.78 | 2.63 | 129.0 | -0.14 | 0.35 |

## 7. Day 8 Multi-Scale Terrain CV Comparison

| model | n_features | split_scheme | oof_roc_auc | auc_gain_vs_day6 | oof_pr_auc | oof_brier | oof_f1_05 | oof_precision_05 | oof_recall_05 | oof_accuracy_05 | fold_auc_mean | fold_auc_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Day 6 Baseline RF (6 feats) | 6 | District GroupKFold (k=7) | 0.8152 | 0.0 | 0.7798 | 0.1744 | 0.7492 | 0.7358 | 0.7631 | 0.7445 | 0.8576 | 0.0726 |
| Upgraded RF (23 feats) | 23 | District GroupKFold (k=7) | 0.8771 | 0.0618 | 0.8543 | 0.1405 | 0.8066 | 0.7923 | 0.8215 | 0.8031 | 0.8969 | 0.0596 |
| Extra Trees (23 feats) | 23 | District GroupKFold (k=7) | 0.8751 | 0.0599 | 0.8515 | 0.1419 | 0.7987 | 0.7916 | 0.806 | 0.7969 | 0.8957 | 0.0634 |
| HistGradientBoosting (23 feats) | 23 | District GroupKFold (k=7) | 0.8667 | 0.0515 | 0.8438 | 0.1502 | 0.7905 | 0.7867 | 0.7944 | 0.7895 | 0.8922 | 0.0664 |
| XGBoost (23 feats) | 23 | District GroupKFold (k=7) | 0.8699 | 0.0547 | 0.8497 | 0.1464 | 0.7933 | 0.7883 | 0.7984 | 0.792 | 0.8934 | 0.0622 |
| Soft Ensemble (23 feats) | 23 | District GroupKFold (k=7) | 0.8748 | 0.0596 | 0.8539 | 0.1424 | 0.7996 | 0.7931 | 0.8063 | 0.798 | 0.897 | 0.0614 |

## Limitations

- OSM coverage varies across rural Sri Lankan highlands; mapped building counts and road totals represent lower bounds.
- Susceptibility probabilities reflect regional ~180 m raster grid screening cells, not site-specific geotechnical surveys.
