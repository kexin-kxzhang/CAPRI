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

from dataset_process.dataset_discharge import get_dataloader_discharge
from dataset_process.dataset_pooled import get_dataloader_pooled
from dataset_process.dataset_nh4 import get_dataloader_NH4
from dataset_process.dataset_no3 import get_dataloader_NO3
from dataset_process.dataset_srp import get_dataloader_SRP
from dataset_process.dataset_tp import get_dataloader_TP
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
    "--dataset", type=str, default="ssc", choices=["ssc", "nitrogen", "phosphorus"]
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

if args.dataset == "ssc":
    get_dataloader_src = get_dataloader_discharge
    get_dataloader_tgt = get_dataloader_pooled
elif args.dataset == "nitrogen":
    get_dataloader_src = get_dataloader_NH4
    get_dataloader_tgt = get_dataloader_NO3
elif args.dataset == "phosphorus":
    get_dataloader_src = get_dataloader_SRP
    get_dataloader_tgt = get_dataloader_TP


src_train_loader, src_valid_loader, src_test_loader, src_scaler, src_mean_scaler = get_dataloader_src(
    sequence_length=args.sequence_length,
    device=args.device,
    training_missing=args.training_missing,
    test_missing=args.test_missing,
    seed=args.seed,
    batch_size=config["train"]["batch_size"],
    missing_ratio=args.testmissingratio,
)

tgt_train_loader, tgt_valid_loader, tgt_test_loader, tgt_scaler, tgt_mean_scaler = get_dataloader_tgt(
    sequence_length=args.sequence_length,
    device=args.device,
    training_missing=args.training_missing,
    test_missing=args.test_missing,
    seed=args.seed,
    batch_size=config["train"]["batch_size"],
    missing_ratio=args.testmissingratio,
)

if args.dataset == "ssc":
    target_dim = 20
elif args.dataset == "nitrogen":
    target_dim = 12
elif args.dataset == "phosphorus":
    target_dim = 12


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



if args.dataset == "ssc":
    adj = pd.read_csv('./data/SSC/SSC_sites_flow_direction.csv', index_col=0).values
elif args.dataset == "nitrogen":
    adj = pd.read_csv('./data/Nitrogen/Nitrogen_sites_flow_direction.csv', index_col=0).values
elif args.dataset == "phosphorus":
    adj = pd.read_csv('./data/Phosphorus/Phosphorus_sites_flow_direction.csv', index_col=0).values     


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
