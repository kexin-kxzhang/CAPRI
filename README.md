# CAPRI

PyTorch implementation of the paper **"Cross-Variable Spatial-Temporal Imputation for Water Quality Data with Missing Values"**.

## Dataset

Data is publicly available at [Water Quality Data](https://www.waterqualitydata.us/).
Please download the relevant datasets and place them into the following folders under the data/ directory:

data/
├─ Nitrogen/
├─ Phosphorus/
└─ SSC/

Here we take **Q→SSC** dataset as an example:

```bash
bash ssc_run_CAPRI_block.sh
