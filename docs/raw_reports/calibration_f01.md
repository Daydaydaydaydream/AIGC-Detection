# 2-fold exact calibration

- mode=prob, w_trufor=0.40, thr=0.41
- combined OOF=0.96324

| fold | score |
|---|---|
| 0 | 0.96490 |
| 1 | 0.96159 |

| bucket | n | score |
|---|---:|---:|
| tiny | 635 | 0.93776 |
| small | 731 | 0.96852 |
| medium | 417 | 0.98072 |
| large | 217 | 0.98645 |
| all | 2000 | 0.96324 |

- CSV: {'MB': 5.764, 'lines': 501, 'rows': 500, 'empty': 1, 'area': 0.1244677074609372, 'id_order': True}