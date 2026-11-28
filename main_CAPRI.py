import argparse
import torch

print(torch.__version__)                
print(torch.cuda.is_available())        
print(torch.cuda.get_device_name(0))    
print(torch.cuda.device_count())        
print(torch.version.cuda)               

import datetime
import json
import yaml
import os
import time
import pandas as pd
import torch.nn as nn

from dataset_process.dataset_generic import DATASETS, get_dataloader
from models.CAPRI import CAPRI_Imputation
from util.utils import train_CAPRI, evaluate_CAPRI
from models.layers import DiffusionGraphConv


parser = argparse.ArgumentParser(description="CAPRI")
parser.add_argument("--config", type=str, default="base.yaml")
parser.add_argument('--device', default='cuda:0')
parser.add_argument("--seed", type=int, default=1)
parser.add_argument(
    "--training_missing", type=str, default="block", choices=["point", "block"]
)
parser.add_argument("--test_missing", type=str, default="block", choices=["point", "block"])
parser.add_argument(
    "--dataset", type=str, default="ssc", choices=["ssc", "no3", "tp"]
)

parser.add_argument("--nsample", type=int, default=100)
parser.add_argument("--testmissingratio", type=float, default=0.2)
parser.add_argument("--sequence_length", type=int, default=16)
parser.add_argument("--correlation_weight", type=float, default=1)
parser.add_argument("--trend_weight", type=float, default=1e-1)

args = parser.parse_args()
print(args)

path = "config/" + args.config
with open(path, "r") as f:
    config = yaml.safe_load(f)

config["model"]["training_missing"] = args.training_missing
config["model"]["test_missing"] = args.test_missing

config["train"]["dataset"] = args.dataset
config["train"]["seed"] = args.seed


print(json.dumps(config, indent=4))

current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") 
foldername = (
    "./save/" + str(args.dataset) + "/" + "CAPRI" + "-" + "Correlation_weight" + "_"+  str(args.correlation_weight) + "Trend_weight" + "_"+  str(args.trend_weight) + "training_missing" + "_"+  str(args.training_missing) + "test_missing" + "_"+  str(args.test_missing) + "_" + current_time + "/"
)

print('model folder:', foldername)
os.makedirs(foldername, exist_ok=True)
with open(foldername + "config.json", "w") as f:
    json.dump(config, f, indent=4)

# source indicator (discharge Q), target indicator, adjacency matrix, number of stations
src_indicator, tgt_indicator, adj_path, target_dim = DATASETS[args.dataset]

src_train_loader, src_valid_loader, src_test_loader, src_scaler, src_mean_scaler = get_dataloader(
    indicator=src_indicator,
    sequence_length=args.sequence_length,
    device=args.device,
    training_missing=args.training_missing,
    test_missing=args.test_missing,
    seed=args.seed,
    batch_size=config["train"]["batch_size"],
    missing_ratio=args.testmissingratio,
)

tgt_train_loader, tgt_valid_loader, tgt_test_loader, tgt_scaler, tgt_mean_scaler = get_dataloader(
    indicator=tgt_indicator,
    sequence_length=args.sequence_length,
    device=args.device,
    training_missing=args.training_missing,
    test_missing=args.test_missing,
    seed=args.seed,
    batch_size=config["train"]["batch_size"],
    missing_ratio=args.testmissingratio,
)

def create_shared_graph_layers(num_layers, in_channels, out_channels, diffusion_steps=2):
    return nn.ModuleList([
        DiffusionGraphConv(
            in_channels=in_channels,
            out_channels=out_channels,
            diffusion_steps=diffusion_steps
        )
        for _ in range(num_layers)
    ])



shared_graph_layers = create_shared_graph_layers(
    num_layers=config["diffusion"]["layers"],  
    in_channels=config["diffusion"]["channels"],  
    out_channels=config["diffusion"]["channels"],  
    diffusion_steps=2
)



adj = pd.read_csv(adj_path, index_col=0).values


src_model = CAPRI_Imputation(
    config,
    args.device,
    graph_layers=shared_graph_layers,
    adj=adj,
    target_dim=target_dim
).to(args.device)

tgt_model = CAPRI_Imputation(
    config,
    args.device,
    graph_layers=shared_graph_layers,
    adj=adj,
    target_dim=target_dim
).to(args.device)

start_time = time.time()
print("Start time:", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))

train_CAPRI(
    src_model,
    tgt_model,
    config["train"],
    src_train_loader,
    tgt_train_loader,
    valid_loader=tgt_valid_loader,
    foldername=foldername,
    correlation_weight=args.correlation_weight,
    trend_weight=args.trend_weight,
    layers=config["diffusion"]["layers"]
    )

evaluate_CAPRI(
    tgt_model,
    tgt_test_loader,
    nsample=args.nsample,
    scaler=tgt_scaler,
    mean_scaler=tgt_mean_scaler,
    foldername=foldername,
)

end_time = time.time()
print("End time:", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
total_seconds = end_time - start_time
hours = total_seconds // 3600
remaining_seconds = total_seconds % 3600
minutes = remaining_seconds // 60
seconds = remaining_seconds % 60
print(
    "Total time: {:.0f}h {:.0f}min {:.4f}s".format(
        hours, minutes, seconds
    )
)
