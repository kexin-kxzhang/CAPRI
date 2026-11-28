# From Quantity to Quality: Cross-Domain Spatial-Temporal Imputation for Water Quality Data with Missing Values (TMLR 2026)

This repository contains the official implementation of our TMLR paper CAPRI:

📘: [From Quantity to Quality: Cross-Domain Spatial-Temporal Imputation for Water Quality Data with Missing Values](https://openreview.net/forum?id=JjAZ7LjMcd).

Here, take the Q→SSC dataset as an example:
## File Structure

- Data:
  - Q→SSC dataset: daily discharge Q (source domain) and suspended sediment concentration SSC (target domain), 20 stations
  - Q→NO3 dataset: Q (source domain) and nitrate NO3 (target domain), 12 stations
  - Q→TP dataset: Q (source domain) and total phosphorus TP (target domain), 12 stations
  - Data is publicly available at [Water Quality Data](https://www.waterqualitydata.us/). Please download the datasets and place them under the `data/` directory (file paths are listed in `dataset_process/dataset_generic.py`).
- Code: Implementation code for our approach

## Experiments

### training and imputation for the Q→SSC dataset
Run `bash ssc_run_CAPRI_block.sh`

```bash
#!/bin/bash

dataset="ssc"
nsample=100
seed=45678
device="cuda:0"
training_missing="block"
test_missing="block"
eval_length=16
Station_nums=20
Correlation_weight=5
Trend_weight=0.01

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
```

For the Q→NO3 and Q→TP datasets, run `bash no3_run_CAPRI_block.sh` and `bash tp_run_CAPRI_block.sh`.
