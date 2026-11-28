"""Generic loader that reproduces the per-indicator loaders of the original CAPRI code.

The masking / splitting / normalisation logic below is copied verbatim from
dataset_process/dataset_pooled.py (target indicators) and from the working-copy
dataset_discharge.py (source indicator, 12-station subset).  The only change is
that the csv path, the station subset and the date range are now parameters
instead of being hard-coded, so that the paper setting (Q as source for all three
targets, 2015-04-15 .. 2022-09-30) can be instantiated for every dataset.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


def get_randmask(observed_mask, min_miss_ratio=0., max_miss_ratio=1.):
    rand_for_mask = torch.rand_like(observed_mask) * observed_mask
    rand_for_mask = rand_for_mask.reshape(-1)
    sample_ratio = np.random.rand()
    sample_ratio = sample_ratio * (max_miss_ratio - min_miss_ratio) + min_miss_ratio
    num_observed = observed_mask.sum().item()
    num_masked = round(num_observed * sample_ratio)
    rand_for_mask[rand_for_mask.topk(num_masked).indices] = -1
    cond_mask = (rand_for_mask > 0).reshape(observed_mask.shape).float()
    return cond_mask


def get_block_mask(observed_mask, eval_length=16):
    rand_sensor_mask = torch.rand_like(observed_mask)
    randint = np.random.randint
    sample_ratio = np.random.rand()
    sample_ratio = sample_ratio * 0.15
    mask = rand_sensor_mask < sample_ratio
    min_seq = int(eval_length / 2)
    max_seq = int(eval_length)
    for col in range(observed_mask.shape[1]):
        idxs = np.flatnonzero(mask[:, col])
        if not len(idxs):
            continue
        fault_len = min_seq
        if max_seq > min_seq:
            fault_len = fault_len + int(randint(max_seq - min_seq))
        idxs_ext = np.concatenate([np.arange(i, i + fault_len) for i in idxs])
        idxs = np.unique(idxs_ext)
        idxs = np.clip(idxs, 0, observed_mask.shape[0] - 1)
        mask[idxs, col] = True
    rand_base_mask = torch.rand_like(observed_mask) < 0.05
    reverse_mask = mask | rand_base_mask
    block_mask = 1 - reverse_mask.to(torch.float32)
    cond_mask = observed_mask.clone()
    cond_mask = block_mask * cond_mask
    return cond_mask


def sample_mask(shape, p=0.0015, p_noise=0.05, max_seq=1, min_seq=1, rng=None):
    if rng is None:
        rand = np.random.random
        randint = np.random.randint
    else:
        rand = rng.random
        randint = rng.integers
    mask = rand(shape) < p
    for col in range(mask.shape[1]):
        idxs = np.flatnonzero(mask[:, col])
        if not len(idxs):
            continue
        fault_len = min_seq
        if max_seq > min_seq:
            fault_len = fault_len + int(randint(max_seq - min_seq))
        idxs_ext = np.concatenate([np.arange(i, i + fault_len) for i in idxs])
        idxs = np.unique(idxs_ext)
        idxs = np.clip(idxs, 0, shape[0] - 1)
        mask[idxs, col] = True
    mask = mask | (rand(mask.shape) < p_noise)
    return mask.astype('uint8')


# ---------------------------------------------------------------- specs
# station list shared by the Q->NO3 and Q->TP settings (12 stations)
STATIONS_12_PADDED = ['04178000', '04182000', '04183000', '04183500', '04185318', '04186500',
                      '04188100', '04190000', '04191058', '04191444', '04191500', '04192500']
# the discharge csv stores the same gauges without the leading zero
STATIONS_12_RAW = [s.lstrip('0') for s in STATIONS_12_PADDED]

START_DATE, END_DATE = '2015/4/15', '2022/9/30'

INDICATORS = {
    # name: (csv path, station subset or None = all columns)
    'Q20':  ('./data/Discharge/SSC_discharge.csv', None),
    'Q12':  ('./data/Discharge/SSC_discharge.csv', STATIONS_12_RAW),
    'SSC':  ('./data/Discharge/SSC_pooled.csv', None),
    'NO3':  ('./data/Nitrate/NO3_pooled.csv', STATIONS_12_PADDED),
    'TP':   ('./data/Phosphorus/TP_pooled.csv', STATIONS_12_PADDED),
    'NH4':  ('./data/Nitrate/NH4_pooled.csv', STATIONS_12_PADDED),
    'SRP':  ('./data/Phosphorus/SRP_pooled.csv', STATIONS_12_PADDED),
}

# dataset name: (source indicator, target indicator, adjacency csv, #stations)
DATASETS = {
    'ssc': ('Q20', 'SSC', './data/Discharge/SSC_sites_flow_direction.csv', 20),
    'no3': ('Q12', 'NO3', './data/Nitrate/flow_direction_12stations.csv', 12),
    'tp':  ('Q12', 'TP',  './data/Phosphorus/flow_direction_12stations.csv', 12),
}


class IndicatorDataset(Dataset):
    def __init__(self, indicator, eval_length=16, seed=1, mode="train", val_len=0.1,
                 test_len=0.2, test_missing='point', training_missing='point', missing_ratio=0.1,
                 train_only_norm=False):
        self.eval_length = eval_length
        self.training_missing = training_missing
        self.mode = mode
        self.use_index = []
        self.cut_length = []

        path, cols = INDICATORS[indicator]
        df = pd.read_csv(path, index_col=0)
        df.index = pd.to_datetime(df.index)
        if cols is not None:
            df = df[cols]
        datetime_idx = sorted(df.index)
        date_range = pd.date_range(datetime_idx[0], datetime_idx[-1], freq='1D')
        df = df.reindex(index=date_range)
        df = df.loc[START_DATE:END_DATE, :]

        data_shape = df.values.shape
        ob_mask = ~np.isnan(df.values)
        df = df.ffill(axis=0)

        self.rng = np.random.default_rng(seed)
        if test_missing == 'block':
            eval_mask = sample_mask(shape=data_shape, p=0.0015, p_noise=0.05,
                                    min_seq=int(self.eval_length / 2),
                                    max_seq=int(self.eval_length * 2), rng=self.rng)
        elif test_missing == 'point':
            eval_mask = sample_mask(shape=data_shape, p=0., p_noise=missing_ratio,
                                    max_seq=int(self.eval_length / 2),
                                    min_seq=int(self.eval_length * 2), rng=self.rng)
        else:
            raise ValueError(test_missing)

        gt_mask = (1 - (eval_mask | (1 - ob_mask))).astype('uint8')

        val_start = int((1 - val_len - test_len) * len(df))
        test_start = int((1 - test_len) * len(df))

        # normalisation statistics: the released pipeline fits them on all observed
        # entries of the full series; train_only_norm restricts them to the training split
        n_stat = val_start if train_only_norm else len(df)
        num_features = data_shape[1]
        self.train_mean = np.zeros(num_features)
        self.train_std = np.zeros(num_features)
        for k in range(num_features):
            tmp_data = df.iloc[:n_stat, k][ob_mask[:n_stat, k] == 1]
            self.train_mean[k] = tmp_data.mean()
            self.train_std[k] = tmp_data.std()
        c_data = ((df.fillna(0).values - self.train_mean) / self.train_std) * ob_mask
        if mode == 'train':
            self.observed_mask = ob_mask[:val_start]
            self.gt_mask = gt_mask[:val_start]
            self.observed_data = c_data[:val_start]
        elif mode == 'valid':
            self.observed_mask = ob_mask[val_start: test_start]
            self.gt_mask = gt_mask[val_start: test_start]
            self.observed_data = c_data[val_start: test_start]
        elif mode == 'test':
            self.observed_mask = ob_mask[test_start:]
            self.gt_mask = gt_mask[test_start:]
            self.observed_data = c_data[test_start:]
        current_length = len(self.observed_mask) - eval_length + 1

        if mode == "test":
            n_sample = len(self.observed_data) // eval_length
            c_index = np.arange(0, 0 + eval_length * n_sample, eval_length)
            self.use_index += c_index.tolist()
            self.cut_length += [0] * len(c_index)
            if len(self.observed_data) % eval_length != 0:
                self.use_index += [current_length - 1]
                self.cut_length += [eval_length - len(self.observed_data) % eval_length]
        else:
            self.use_index = np.arange(current_length)
            self.cut_length = [0] * len(self.use_index)

    def __getitem__(self, org_index):
        index = self.use_index[org_index]
        ob_data = self.observed_data[index: index + self.eval_length]
        ob_mask = self.observed_mask[index: index + self.eval_length]
        ob_mask_t = torch.tensor(ob_mask).float()
        gt_mask = self.gt_mask[index: index + self.eval_length]
        if self.mode != 'train':
            cond_mask = torch.tensor(gt_mask).to(torch.float32)
        else:
            if self.training_missing != 'point':
                cond_mask = get_block_mask(ob_mask_t, eval_length=self.eval_length)
            else:
                cond_mask = get_randmask(ob_mask_t)
        return {
            "observed_data": ob_data,
            "observed_mask": ob_mask,
            "gt_mask": gt_mask,
            "timepoints": np.arange(self.eval_length),
            "cut_length": self.cut_length[org_index],
            "cond_mask": cond_mask,
        }

    def __len__(self):
        return len(self.use_index)


def get_dataloader(indicator, sequence_length, batch_size, device, seed=1, val_len=0.1,
                   num_workers=4, test_missing='block', training_missing='block', missing_ratio=0.1,
                   train_only_norm=False):
    kw = dict(indicator=indicator, eval_length=sequence_length, seed=seed,
              test_missing=test_missing, training_missing=training_missing,
              missing_ratio=missing_ratio, train_only_norm=train_only_norm)
    dataset = IndicatorDataset(mode="train", **kw)
    train_loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    dataset_test = IndicatorDataset(mode="test", **kw)
    test_loader = DataLoader(dataset_test, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    dataset_valid = IndicatorDataset(mode="valid", val_len=val_len, **kw)
    valid_loader = DataLoader(dataset_valid, batch_size=batch_size, num_workers=num_workers, shuffle=False)

    scaler = torch.from_numpy(dataset.train_std).to(device).float()
    mean_scaler = torch.from_numpy(dataset.train_mean).to(device).float()
    return train_loader, valid_loader, test_loader, scaler, mean_scaler
