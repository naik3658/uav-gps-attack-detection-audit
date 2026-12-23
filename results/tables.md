## LOFO (UAV Attack Dataset, 10 flights)

| features | model | F1 | PR-AUC | FPR | live spoof rec | live jam rec | SITL spoof rec | FPR live_normal | runs |
|---|---|---|---|---|---|---|---|---|---|
| DISP20 | iforest | 0.342 ± 0.009 | 0.357 ± 0.003 | 0.0141 ± 0.0010 | 0.67 ± 0.01 | 0.80 ± 0.00 | 0.00 | 0.270 ± 0.016 | 3 |
| DISP20 | phys | 0.268 | 0.502 | 0.0382 | 0.89 | 0.97 | 0.00 | 0.328 | 1 |
| DISP20 | rf | 0.757 ± 0.009 | 0.884 ± 0.005 | 0.0024 ± 0.0002 | 0.82 ± 0.03 | 0.05 ± 0.02 | 0.99 | 0.069 ± 0.006 | 5 |
| DISP20 | xgb | 0.835 ± 0.014 | 0.815 ± 0.037 | 0.0023 ± 0.0006 | 0.84 | 0.45 ± 0.01 | 0.97 ± 0.04 | 0.066 ± 0.018 | 5 |
| PCR_KIN | phys | 0.603 | 0.478 | 0.0094 | 0.39 | 0.02 | 0.99 | 0.000 | 1 |
| PCR_KIN | rf | 0.740 ± 0.004 | 0.889 ± 0.005 | 0.0012 ± 0.0001 | 0.39 | 0.04 ± 0.01 | 0.99 | 0.028 ± 0.002 | 5 |
| PCR | iforest | 0.463 ± 0.002 | 0.442 ± 0.009 | 0.0080 ± 0.0007 | 0.93 ± 0.02 | 0.89 ± 0.03 | 0.02 ± 0.00 | 0.026 ± 0.003 | 3 |
| PCR | lstm | 0.912 ± 0.025 | 0.957 ± 0.005 | 0.0029 ± 0.0015 | 0.75 ± 0.10 | 1.00 ± 0.00 | 0.95 ± 0.01 | 0.013 ± 0.018 | 3 |
| PCR | phys | 0.415 | 0.436 | 0.0147 | 0.95 | 1.00 | 0.00 | 0.153 | 1 |
| PCR | rf | 0.983 ± 0.004 | 0.992 ± 0.000 | 0.0000 | 0.84 | 0.97 ± 0.03 | 0.99 | 0.000 | 5 |
| PCR | xgb | 0.871 ± 0.012 | 0.971 ± 0.005 | 0.0049 ± 0.0002 | 0.87 ± 0.02 | 0.93 ± 0.03 | 0.95 ± 0.02 | 0.011 ± 0.005 | 5 |
| RAW20 | ae | 0.159 | 0.363 | 0.0910 | 0.92 | 1.00 | 0.01 | 0.434 | 1 |
| RAW20 | iforest | 0.368 ± 0.006 | 0.388 ± 0.000 | 0.0169 ± 0.0006 | 0.88 ± 0.02 | 0.91 ± 0.01 | 0.00 | 0.316 ± 0.020 | 3 |
| RAW20 | lstm | 0.254 ± 0.067 | 0.228 ± 0.139 | 0.0304 ± 0.0050 | 0.87 ± 0.04 | 0.39 ± 0.31 | 0.21 ± 0.09 | 0.001 ± 0.001 | 3 |
| RAW20 | phys | 0.268 | 0.440 | 0.0382 | 0.89 | 0.97 | 0.00 | 0.328 | 1 |
| RAW20 | rf | 0.755 ± 0.002 | 0.857 ± 0.008 | 0.0021 ± 0.0001 | 0.85 ± 0.01 | 0.00 | 1.00 ± 0.00 | 0.060 ± 0.002 | 5 |
| RAW20 | xgb | 0.732 ± 0.020 | 0.730 ± 0.008 | 0.0052 ± 0.0002 | 0.95 | 0.13 ± 0.09 | 0.98 ± 0.03 | 0.141 ± 0.002 | 5 |
| RESID | phys | 0.415 | 0.436 | 0.0147 | 0.95 | 1.00 | 0.00 | 0.153 | 1 |

## PCR vs RAW20 paired Wilcoxon (per attack flight balanced accuracy)

{
 "rf": {
  "n_pairs": 25,
  "mean_diff_PCR_minus_RAW": 0.09574035087719297,
  "p": 0.0625089161964483
 },
 "xgb": {
  "n_pairs": 25,
  "mean_diff_PCR_minus_RAW": 0.04621685344457654,
  "p": 0.5933451173428277
 },
 "iforest": {
  "n_pairs": 15,
  "mean_diff_PCR_minus_RAW": 0.015516878705044642,
  "p": 0.012063323418854825
 },
 "phys": {
  "n_pairs": 5,
  "mean_diff_PCR_minus_RAW": 0.08153734801223081,
  "p": 0.5
 },
 "lstm": {
  "n_pairs": 15,
  "mean_diff_PCR_minus_RAW": 0.28150591823488774,
  "p": 0.0026055629474458766
 }
}

## Leaky

| rows_RAW20_rf | F1 0.9998 ± 0.0003 | rec 1.0000 | FPR 0.0001 ± 0.0001 |
| win_RAW20_rf | F1 0.9995 ± 0.0007 | rec 0.9993 ± 0.0015 | FPR 0.0000 ± 0.0000 |
| win_RAW20_xgb | F1 0.9993 ± 0.0007 | rec 0.9989 ± 0.0015 | FPR 0.0000 ± 0.0000 |

## Transfer

- all|DISP20|rf: fr_alarms_per_hour 1.547 ± 0.079; fr_flights_with_alarm 0.078 ± 0.008; fr_window_fpr 0.019 ± 0.000
- all|DISP20|xgb: fr_alarms_per_hour 2.059 ± 0.261; fr_flights_with_alarm 0.125 ± 0.006; fr_window_fpr 0.021 ± 0.002
- all|PCR|rf: fr_alarms_per_hour 3.335 ± 0.181; fr_flights_with_alarm 0.211 ± 0.001; fr_window_fpr 0.021 ± 0.000
- all|PCR|xgb: fr_alarms_per_hour 69.666 ± 4.008; fr_flights_with_alarm 0.590 ± 0.015; fr_window_fpr 0.147 ± 0.011
- all|RAW20|rf: fr_alarms_per_hour 2.873 ± 0.188; fr_flights_with_alarm 0.176 ± 0.004; fr_window_fpr 0.103 ± 0.000
- all|RAW20|xgb: fr_alarms_per_hour 5.785 ± 0.387; fr_flights_with_alarm 0.376 ± 0.035; fr_window_fpr 0.262 ± 0.001
- fr|DISP20|iforest: delay_live_gps_jam --; delay_live_gps_spoof 12.667 ± 0.236; delay_plane_sitl_gps_spoof 0.000; delay_quad_sitl_gps_spoof --; delay_vtol_sitl_gps_spoof 10.333 ± 0.471; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fpr_plane_sitl_gps_spoof 0.043 ± 0.020; fpr_quad_sitl_gps_spoof 0.000; fpr_vtol_sitl_gps_spoof 0.034 ± 0.017; fr_alarms_per_hour 5.397 ± 1.595; fr_flights_with_alarm 0.194 ± 0.051; fr_window_fpr 0.009 ± 0.003; rec_live_gps_jam 0.033 ± 0.021; rec_live_gps_spoof 0.211 ± 0.037; rec_plane_sitl_gps_spoof 0.040 ± 0.032; rec_quad_sitl_gps_spoof 0.000; rec_vtol_sitl_gps_spoof 0.271 ± 0.077
- fr|DISP20|phys: delay_live_gps_jam --; delay_live_gps_spoof --; delay_plane_sitl_gps_spoof 1.000; delay_quad_sitl_gps_spoof 1.333 ± 0.236; delay_vtol_sitl_gps_spoof 1.000; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fpr_plane_sitl_gps_spoof 0.024 ± 0.012; fpr_quad_sitl_gps_spoof 0.000 ± 0.000; fpr_vtol_sitl_gps_spoof 0.008 ± 0.009; fr_alarms_per_hour 2.333 ± 0.145; fr_flights_with_alarm 0.092 ± 0.010; fr_window_fpr 0.013 ± 0.002; rec_live_gps_jam 0.000; rec_live_gps_spoof 0.000; rec_plane_sitl_gps_spoof 1.000; rec_quad_sitl_gps_spoof 0.989 ± 0.008; rec_vtol_sitl_gps_spoof 1.000
- fr|PCR|iforest: delay_live_gps_jam --; delay_live_gps_spoof 13.333 ± 0.236; delay_plane_sitl_gps_spoof --; delay_quad_sitl_gps_spoof --; delay_vtol_sitl_gps_spoof 10.000; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fpr_plane_sitl_gps_spoof 0.006 ± 0.002; fpr_quad_sitl_gps_spoof 0.000; fpr_vtol_sitl_gps_spoof 0.004 ± 0.003; fr_alarms_per_hour 3.000 ± 0.079; fr_flights_with_alarm 0.143 ± 0.029; fr_window_fpr 0.008 ± 0.003; rec_live_gps_jam 0.007 ± 0.005; rec_live_gps_spoof 0.149 ± 0.033; rec_plane_sitl_gps_spoof 0.011 ± 0.016; rec_quad_sitl_gps_spoof 0.000; rec_vtol_sitl_gps_spoof 0.073 ± 0.068
- fr|PCR|phys: delay_live_gps_jam 4.000; delay_live_gps_spoof --; delay_plane_sitl_gps_spoof --; delay_quad_sitl_gps_spoof --; delay_vtol_sitl_gps_spoof --; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fpr_plane_sitl_gps_spoof 0.001 ± 0.002; fpr_quad_sitl_gps_spoof 0.000; fpr_vtol_sitl_gps_spoof 0.000; fr_alarms_per_hour 2.167 ± 0.423; fr_flights_with_alarm 0.082 ± 0.008; fr_window_fpr 0.009 ± 0.004; rec_live_gps_jam 0.030; rec_live_gps_spoof 0.009 ± 0.012; rec_plane_sitl_gps_spoof 0.000; rec_quad_sitl_gps_spoof 0.000; rec_vtol_sitl_gps_spoof 0.000
- fr|RAW20|iforest: delay_live_gps_jam 18.000; delay_live_gps_spoof 12.667 ± 0.236; delay_plane_sitl_gps_spoof 0.000; delay_quad_sitl_gps_spoof --; delay_vtol_sitl_gps_spoof 10.500; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fpr_plane_sitl_gps_spoof 0.092 ± 0.020; fpr_quad_sitl_gps_spoof 0.000; fpr_vtol_sitl_gps_spoof 0.078 ± 0.027; fr_alarms_per_hour 5.630 ± 1.963; fr_flights_with_alarm 0.204 ± 0.049; fr_window_fpr 0.009 ± 0.003; rec_live_gps_jam 0.067 ± 0.045; rec_live_gps_spoof 0.211 ± 0.037; rec_plane_sitl_gps_spoof 0.006 ± 0.008; rec_quad_sitl_gps_spoof 0.000; rec_vtol_sitl_gps_spoof 0.096 ± 0.079
- fr|RAW20|phys: delay_live_gps_jam --; delay_live_gps_spoof --; delay_plane_sitl_gps_spoof 0.500; delay_quad_sitl_gps_spoof --; delay_vtol_sitl_gps_spoof 17.000; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fpr_plane_sitl_gps_spoof 0.056 ± 0.011; fpr_quad_sitl_gps_spoof 0.000; fpr_vtol_sitl_gps_spoof 0.031 ± 0.015; fr_alarms_per_hour 2.611 ± 0.370; fr_flights_with_alarm 0.086 ± 0.015; fr_window_fpr 0.014 ± 0.002; rec_live_gps_jam 0.000; rec_live_gps_spoof 0.000; rec_plane_sitl_gps_spoof 0.051 ± 0.014; rec_quad_sitl_gps_spoof 0.000; rec_vtol_sitl_gps_spoof 0.034 ± 0.037
- s2r|DISP20|iforest: delay_live_gps_jam 5.000 ± 3.266; delay_live_gps_spoof 4.667 ± 1.700; fpr_live_gps_jam 0.060 ± 0.049; fpr_live_gps_spoof 0.023 ± 0.032; fpr_live_normal 0.056 ± 0.057; fr_alarms_per_hour 64.825 ± 9.734; fr_flights_with_alarm 0.662 ± 0.044; fr_window_fpr 0.172 ± 0.027; rec_live_gps_jam 0.643 ± 0.108; rec_live_gps_spoof 0.588 ± 0.066
- s2r|DISP20|phys: delay_live_gps_jam 4.000; delay_live_gps_spoof --; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fr_alarms_per_hour 11.360 ± 0.000; fr_flights_with_alarm 0.929; fr_window_fpr 0.889 ± 0.000; rec_live_gps_jam 0.030; rec_live_gps_spoof 0.132
- s2r|DISP20|rf: delay_live_gps_jam --; delay_live_gps_spoof --; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fr_alarms_per_hour 0.000; fr_flights_with_alarm 0.000; fr_window_fpr 0.000; rec_live_gps_jam 0.000; rec_live_gps_spoof 0.000
- s2r|DISP20|xgb: delay_live_gps_jam --; delay_live_gps_spoof --; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fr_alarms_per_hour 0.000; fr_flights_with_alarm 0.000; fr_window_fpr 0.000; rec_live_gps_jam 0.000; rec_live_gps_spoof 0.000
- s2r|PCR|iforest: delay_live_gps_jam 5.000; delay_live_gps_spoof 6.167 ± 2.593; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fr_alarms_per_hour 35.616 ± 1.692; fr_flights_with_alarm 0.479 ± 0.019; fr_window_fpr 0.103 ± 0.010; rec_live_gps_jam 0.323 ± 0.031; rec_live_gps_spoof 0.509 ± 0.033
- s2r|PCR|phys: delay_live_gps_jam --; delay_live_gps_spoof --; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fr_alarms_per_hour 1.235; fr_flights_with_alarm 0.065; fr_window_fpr 0.029; rec_live_gps_jam 0.000; rec_live_gps_spoof 0.000
- s2r|PCR|rf: delay_live_gps_jam --; delay_live_gps_spoof --; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fr_alarms_per_hour 0.723; fr_flights_with_alarm 0.065; fr_window_fpr 0.004 ± 0.000; rec_live_gps_jam 0.000; rec_live_gps_spoof 0.000
- s2r|PCR|xgb: delay_live_gps_jam --; delay_live_gps_spoof --; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fr_alarms_per_hour 0.392; fr_flights_with_alarm 0.040; fr_window_fpr 0.002; rec_live_gps_jam 0.000; rec_live_gps_spoof 0.000
- s2r|RAW20|iforest: delay_live_gps_jam 3.000 ± 4.243; delay_live_gps_spoof 3.167 ± 0.624; fpr_live_gps_jam 0.248 ± 0.157; fpr_live_gps_spoof 0.172 ± 0.123; fpr_live_normal 0.227 ± 0.162; fr_alarms_per_hour 82.261 ± 7.954; fr_flights_with_alarm 0.767 ± 0.045; fr_window_fpr 0.260 ± 0.053; rec_live_gps_jam 0.773 ± 0.116; rec_live_gps_spoof 0.667 ± 0.081
- s2r|RAW20|phys: delay_live_gps_jam 4.000; delay_live_gps_spoof --; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fr_alarms_per_hour 11.360 ± 0.000; fr_flights_with_alarm 0.929; fr_window_fpr 0.889 ± 0.000; rec_live_gps_jam 0.030; rec_live_gps_spoof 0.132
- s2r|RAW20|rf: delay_live_gps_jam --; delay_live_gps_spoof --; fpr_live_gps_jam 0.000; fpr_live_gps_spoof 0.000; fpr_live_normal 0.000; fr_alarms_per_hour 1.838 ± 1.282; fr_flights_with_alarm 0.088 ± 0.004; fr_window_fpr 0.085 ± 0.002; rec_live_gps_jam 0.000; rec_live_gps_spoof 0.000
- s2r|RAW20|xgb: delay_live_gps_jam 0.000; delay_live_gps_spoof 0.000; fpr_live_gps_jam 0.333 ± 0.471; fpr_live_gps_spoof 0.333 ± 0.471; fpr_live_normal 0.333 ± 0.471; fr_alarms_per_hour 3.546 ± 3.778; fr_flights_with_alarm 0.362 ± 0.386; fr_window_fpr 0.362 ± 0.386; rec_live_gps_jam 0.333 ± 0.471; rec_live_gps_spoof 0.333 ± 0.471

## Vehicle calibration

{}

## Shortcut

{
 "RAW20": [
  0.9901810567586246,
  0.012717881891276537
 ],
 "DISP20": [
  0.9903777745131341,
  0.01273025434385107
 ],
 "PCR": [
  0.9890798635581838,
  0.014723271732558208
 ],
 "PCR_KIN": [
  0.9603024225291483,
  0.016084016138844793
 ],
 "RESID": [
  0.9868596209543161,
  0.011731315782407015
 ],
 "importance_RAW20": [
  [
   "lon",
   0.37726317876529725
  ],
  [
   "lat",
   0.21015862136269178
  ],
  [
   "eph",
   0.12958903600702024
  ],
  [
   "epv",
   0.08043307061002822
  ],
  [
   "yaw",
   0.027846085240844427
  ],
  [
   "accel_y",
   0.02712885622077658
  ],
  [
   "satellites_used",
   0.02637549482587974
  ],
  [
   "vel_n_m_s",
   0.023509311265068986
  ],
  [
   "vx",
   0.01751096174752054
  ],
  [
   "accel_x",
   0.016503670539820492
  ],
  [
   "pitch",
   0.01621571458898129
  ],
  [
   "vel_d_m_s",
   0.01365852785503367
  ],
  [
   "accel_z",
   0.010953461438411102
  ],
  [
   "vel_e_m_s",
   0.005888914763008287
  ],
  [
   "vy",
   0.005266461251057489
  ],
  [
   "gyro_x",
   0.004237876911559139
  ],
  [
   "roll",
   0.003054011444619688
  ],
  [
   "gyro_z",
   0.002537970840855105
  ],
  [
   "gyro_y",
   0.0018560390411511691
  ],
  [
   "fix_type",
   1.2735280374934313e-05
  ]
 ]
}