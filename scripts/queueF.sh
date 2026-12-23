set -x
python3 run_shortcut.py > out/shortcut.log 2>&1
for a in "PCR iforest" "RESID phys" "PCR phys" "RAW20 phys" "DISP20 iforest"; do python3 run_vsweep.py $a out; done
for fs in PCR RAW20 DISP20; do for m in rf xgb; do python3 run_transfer.py all $fs $m 0,1,2 out; done; done
for fs in PCR DISP20 RAW20; do
  for m in phys iforest rf xgb; do python3 run_transfer.py s2r $fs $m 0,1,2 out; done
  for m in phys iforest; do python3 run_transfer.py fr $fs $m 0,1,2 out; done
done
