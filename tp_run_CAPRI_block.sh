
#!/bin/bash

dataset="phosphorus"
nsample=100
seed=45678
device="cuda:0"
training_missing="block"
test_missing="block"
eval_length=16
Station_nums=12
Correlation_weight=1
Trend_weight=0.0001

logdir="./logs/${dataset}/CAPRI/${test_missing}"
mkdir -p $logdir

log_file="${logdir}/eval_length_${eval_length}-corr_${Correlation_weight}-trend_${Trend_weight}-training_missing_${training_missing}-test_missing_${test_missing}-nsample_${nsample}-seed_${seed}.log"

nohup python main_CAPRI.py \
  --dataset $dataset \
  --sequence_length ${eval_length} \
  --nsample $nsample --seed $seed \
  --device $device \
  --correlation_weight $Correlation_weight \
  --trend_weight $Trend_weight \
  --training_missing $training_missing \
  --test_missing $test_missing > "$log_file" 2>&1 &

wait