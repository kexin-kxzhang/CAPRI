import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from tqdm import tqdm
import pickle
from torch import nn
import copy
import pandas as pd

from util.alignment import correlation_alignment_loss, frequency_trend_alignment_loss

def train_CAPRI(
    src_model,
    tgt_model,
    config,
    src_train_loader,
    tgt_train_loader,
    valid_loader=None,
    valid_epoch_interval=20,
    foldername="",
    correlation_weight=1.0,
    trend_weight=1e-1,
    layers=4
):
    
    """Train CAPRI with source and target variables."""
    # Optimizers
    src_optimizer = Adam(src_model.parameters(), lr=config["lr"], weight_decay=1e-6)
    tgt_optimizer = Adam(tgt_model.parameters(), lr=config["lr"], weight_decay=1e-6)

    # Model saving path
    if foldername != "":
        output_path = foldername + "/model.pth"

    p1 = int(0.75 * config["epochs"])
    p2 = int(0.9 * config["epochs"])

    # Learning rate schedulers
    src_lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        src_optimizer, milestones=[p1, p2], gamma=0.1
    )
    tgt_lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        tgt_optimizer, milestones=[p1, p2], gamma=0.1
    )

    best_valid_loss = 1e10
    for epoch in range(config["epochs"]):
        src_model.train()
        tgt_model.train()
        avg_loss, batch_count = 0.0, 0

        with tqdm(src_train_loader, mininterval=5.0, maxinterval=50.0) as src_it, \
            tqdm(tgt_train_loader, mininterval=5.0, maxinterval=50.0) as tgt_it:
            for src_batch, tgt_batch in zip(src_it, tgt_it):
                src_optimizer.zero_grad()
                tgt_optimizer.zero_grad()

                # Forward passes
                src_loss, src_hidden_states, t = src_model(src_batch)  
                tgt_loss, tgt_hidden_states, _ = tgt_model(tgt_batch, tgt_t=t)
                total_loss = 1 * src_loss + 1 * tgt_loss

                corr_loss, trend_loss = 0.0, 0.0

                # Hidden state alignment losses
                if correlation_weight > 0 or trend_weight > 0:
                    for i in range(layers):
                        H_s, H_t = src_hidden_states[i], tgt_hidden_states[i]

                        if correlation_weight > 0:
                            corr_loss += correlation_alignment_loss(H_s, H_t)

                        if trend_weight > 0:
                            trend_loss += frequency_trend_alignment_loss(H_s, H_t)

                    total_loss += correlation_weight * corr_loss + trend_weight * trend_loss


                # Backpropagation
                total_loss.backward()
                src_optimizer.step()
                tgt_optimizer.step()

                avg_loss += total_loss.item()
                batch_count += 1

                tgt_it.set_postfix(
                    ordered_dict={
                        "avg_epoch_loss": avg_loss / batch_count,
                        "epoch": epoch,
                    },
                    refresh=False,
                )

                if batch_count >= config["itr_per_epoch"]:
                    break

            src_lr_scheduler.step()
            tgt_lr_scheduler.step()

        # Validation
        if valid_loader is not None and (epoch + 1) % valid_epoch_interval == 0:
            tgt_model.eval()
            avg_valid_loss = 0.0

            with torch.no_grad():
                with tqdm(valid_loader, mininterval=5.0, maxinterval=50.0) as it:
                    for batch_idx, valid_batch in enumerate(it, start=1):
                        val_loss = tgt_model(valid_batch, is_train=0)
                        avg_valid_loss += val_loss.item()
                        it.set_postfix(
                            ordered_dict={
                                "valid_avg_epoch_loss": avg_valid_loss / batch_idx,
                                "epoch": epoch,
                            },
                            refresh=False,
                        )

            avg_valid_loss /= batch_idx
            if avg_valid_loss < best_valid_loss:
                best_valid_loss = avg_valid_loss
                print(f"\n Best validation loss updated to {best_valid_loss:.4f} at epoch {epoch}")

    if foldername != "":
        torch.save(tgt_model.state_dict(), output_path)


def quantile_loss(target, forecast, q: float, eval_points) -> float:
    return 2 * torch.sum(
        torch.abs((forecast - target) * eval_points * ((target <= forecast) * 1.0 - q))
    )

def calc_denominator(target, eval_points):
    return torch.sum(torch.abs(target * eval_points))


def calc_quantile_CRPS(target, forecast, eval_points, mean_scaler, scaler):

    target = target * scaler + mean_scaler
    forecast = forecast * scaler + mean_scaler

    quantiles = np.arange(0.05, 1.0, 0.05)
    denom = calc_denominator(target, eval_points)
    CRPS = 0
    for i in range(len(quantiles)):
        q_pred = []
        for j in range(len(forecast)):
            q_pred.append(torch.quantile(forecast[j : j + 1], quantiles[i], dim=1))
        q_pred = torch.cat(q_pred, 0)
        q_loss = quantile_loss(target, q_pred, quantiles[i], eval_points)
        CRPS += q_loss / denom
    return CRPS.item() / len(quantiles)



def evaluate_CAPRI(model, test_loader, nsample=100, scaler=1, mean_scaler=0, foldername=""):

    with torch.no_grad():
        model.eval()
        mse_total = 0
        mae_total = 0
        evalpoints_total = 0

        all_target = []
        all_observed_point = []
        all_observed_time = []
        all_evalpoint = []
        all_generated_samples = []

        with tqdm(test_loader, mininterval=5.0, maxinterval=50.0) as it:
            for batch, test_batch in enumerate(it, start=1):
                output = model.evaluate(test_batch, nsample)

                samples, c_target, eval_points, observed_points, observed_time = output
                samples = samples.permute(0, 1, 3, 2) 
                c_target = c_target.permute(0, 2, 1) 
                eval_points = eval_points.permute(0, 2, 1)
                observed_points = observed_points.permute(0, 2, 1)

                samples_median = samples.median(dim=1)
                all_target.append(c_target)
                all_evalpoint.append(eval_points)
                all_observed_point.append(observed_points)
                all_observed_time.append(observed_time)
                all_generated_samples.append(samples)

                mse_current = (
                    ((samples_median.values - c_target) * eval_points) ** 2
                ) * (scaler ** 2)
                mae_current = (
                    torch.abs((samples_median.values - c_target) * eval_points) 
                ) * scaler

                mse_total += mse_current.sum().item()
                mae_total += mae_current.sum().item()
                evalpoints_total += eval_points.sum().item()

                it.set_postfix(
                    ordered_dict={
                        "rmse_total": np.sqrt(mse_total / evalpoints_total),
                        "mae_total": mae_total / evalpoints_total,
                        "batch": batch,
                    },
                    refresh=True,
                )

            with open(
                foldername + "/generated_outputs_nsample" + str(nsample) + ".pk", "wb"
            ) as f:
                all_target = torch.cat(all_target, dim=0)
                all_evalpoint = torch.cat(all_evalpoint, dim=0)
                all_observed_point = torch.cat(all_observed_point, dim=0)
                all_observed_time = torch.cat(all_observed_time, dim=0)
                all_generated_samples = torch.cat(all_generated_samples, dim=0)

                pickle.dump(
                    [
                        all_generated_samples,
                        all_target,
                        all_evalpoint,
                        all_observed_point,
                        all_observed_time,
                        scaler,
                        mean_scaler,
                    ],
                    f,
                )

            CRPS = calc_quantile_CRPS(
                all_target, all_generated_samples, all_evalpoint, mean_scaler, scaler
            )

            with open(
                foldername + "/result_nsample" + str(nsample) + ".pk", "wb"
            ) as f:
                pickle.dump(
                    [
                        np.sqrt(mse_total / evalpoints_total),
                        mae_total / evalpoints_total,
                        CRPS,
                    ],
                    f,
                )
                print("RMSE:", np.sqrt(mse_total / evalpoints_total))
                print("MAE:", mae_total / evalpoints_total)
                print("CRPS:", CRPS)