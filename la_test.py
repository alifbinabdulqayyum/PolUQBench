# %%
import json
import numpy as np
import torch
import random
from torch.utils.data import DataLoader
# import argparse
from functools import partial
import os
from tqdm import tqdm
from lightning.pytorch import seed_everything
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch import callbacks

# %%

torch.set_float32_matmul_precision('medium')

# %%
from torch.utils.data import Dataset
from lightning import LightningDataModule
from torch.utils.data import Sampler

class BatchSampler(Sampler):
    '''
    A `torch.utils.data.Sampler` which samples batches according to a
    maximum number of graph nodes.
    
    :param node_counts: array of node counts in the dataset to sample from
    :param max_batch_nodes: the maximum number of nodes in any batch,
                    including batches of a single element
    :param shuffle: if `True`, batches in shuffled order
    '''
    def __init__(self, node_counts, max_batch_nodes=10000, shuffle=True):
        
        self.node_counts = node_counts
        self.idx = [i for i in range(len(node_counts)) if node_counts[i] <= max_batch_nodes]
        self.shuffle = shuffle
        self.max_batch_nodes = max_batch_nodes
        self._form_batches()
    
    def _form_batches(self):
        self.batches = []
        if self.shuffle: random.shuffle(self.idx)
        idx = self.idx
        while idx:
            batch = []
            max_n_node = 0
            while idx:
                if max(self.node_counts[idx[0]], max_n_node) * (len(batch) + 1) > self.max_batch_nodes:
                    break
                next_idx, idx = idx[0], idx[1:]
                current_n_node = self.node_counts[next_idx]
                if current_n_node > max_n_node:
                    max_n_node = current_n_node
                batch.append(next_idx)
            self.batches.append(batch)
    
    def __len__(self): 
        if not self.batches: self._form_batches()
        return len(self.batches)
    
    def __iter__(self):
        if not self.batches: self._form_batches()
        for batch in self.batches: yield batch

class PolyEmbedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = self.dataset[idx]
        feature = np.mean(data['features'], axis=0, dtype=np.float32)
        label = np.array([data['label']], dtype=np.float32)
        # return feature, label
        return {
            'input': torch.tensor(feature),
            'target': torch.tensor(label),
        }

class PolyEmbedDataModule(LightningDataModule):
    def __init__(self, 
                 data_dir:str, 
                 label_name:str, 
                 valid_split_idx:int, 
                 num_splits:int=5, 
                 max_label:float=1.0,
                 embed_dim:int=768,
                 split_ood:bool=False):
        super().__init__()
        self.data_dir = data_dir #"./data-PolyNC"
        self.label_name = label_name
        self.num_splits = num_splits
        self.valid_split_idx = valid_split_idx
        self.max_label = max_label
        self.embed_dim = embed_dim
        self.split_ood = split_ood

    def process_data_line(self, data, property_name:str):
        data_return = {}
        data_return['label'] = data[f"{property_name}"]/self.max_label
        data_return['features'] = data['features']
        data_return['SMILES'] = data['SMILES']
        data_return['id'] = data['id']
        token_num = len(data["features"])
        return data_return, token_num

    def process_dataset_from_json(self):
        dataset, token_nums = [], []
        file = os.path.join(self.data_dir, f"{self.label_name}.json")
        for l in open(file):
            data = json.loads(l)
            data, token_num = self.process_data_line(data, self.label_name)
            dataset.append(data)
            token_nums.append(token_num)
        return dataset, token_nums    
    
    def prepare_data(self):
        
        dataset, token_nums = self.process_dataset_from_json()

        if self.split_ood:
            labels = [data['label'] for data in dataset]
            indexed_list = [(value, i) for i, value in enumerate(labels)]
            sorted_indexed_list = [idx for _, idx in sorted(indexed_list, key=lambda x: x[0])]
            splits = np.array_split(sorted_indexed_list, self.num_splits)            
        else:
            splits = np.array_split(np.arange(len(dataset)), self.num_splits)

        split_idx = np.arange(self.num_splits).tolist()

        valid_split_idx = self.valid_split_idx
        valid_idx = splits[valid_split_idx].tolist()
        split_idx.remove(valid_split_idx)

        train_idx = []
        for idx in split_idx:
            train_idx.extend(splits[idx])

        self.train_data, self.train_token_nums = [dataset[idx] for idx in train_idx], [token_nums[idx] for idx in train_idx]
        self.valid_data, self.valid_token_nums = [dataset[idx] for idx in valid_idx], [token_nums[idx] for idx in valid_idx]

    def setup(self, 
        stage:str,
        num_workers:int=1,
        train_batch_size:int=32,
        valid_batch_size:int=32,
        test_batch_size:int=1):

        # Assign train/val datasets for use in dataloaders
        if stage == "fit":
            self.train_dataset = PolyEmbedDataset(self.train_data) #self.train_data #
            self.valid_dataset = PolyEmbedDataset(self.valid_data) #self.valid_data #

            self.train_batch_size = train_batch_size
            self.valid_batch_size = valid_batch_size

        # Assign test dataset for use in dataloader(s)
        if stage == "test":
            self.test_dataset = PolyEmbedDataset(self.valid_data) #self.valid_data #

            self.test_batch_size = test_batch_size

        self.num_workers = num_workers

    def collate_fn(
        self,
        examples,
    ):
        features, labels = [], []
        smiles, ids = [], []
        attn_masks = []
            
        max_len = 0
        for e in examples:
            features.append(e["features"])        
            labels.append(e["label"])
            smiles.append(e["SMILES"])
            ids.append(e["id"])
            max_len = max(max_len, len(e["features"]))
            attn_masks.append(torch.ones(size=(len(e["features"]),), dtype=torch.float))

        feats, attention_masks = [], []
        for feature, attn_mask in zip(features, attn_masks):
            feat = torch.cat(
                [
                    torch.tensor(feature, dtype=torch.float), 
                    torch.zeros((max_len-len(feature), self.embed_dim), dtype=torch.float)
                ], dim=0)
            attention_mask = torch.cat(
                [
                    attn_mask,
                    torch.zeros((max_len-len(feature)), dtype=torch.float)
                ]
            )
            feats.append(feat)
            attention_masks.append(attention_mask)
        
        data_dict = {}
        data_dict['features'] = torch.stack(feats, dim=0)
        data_dict['attention_masks'] = torch.stack(attention_masks, dim=0)
        data_dict['label'] = torch.tensor(labels, dtype=torch.float)

        # return data_dict
        return {
            'input': torch.cat([data_dict['attention_masks'][...,None], data_dict['features']], dim=-1),
            'target': data_dict['label'][:,None]
        }

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, 
            num_workers=self.num_workers, 
            shuffle=True,
            batch_size=self.train_batch_size,
        )
        #     collate_fn=self.collate_fn,
        #     batch_sampler=BatchSampler(self.train_token_nums, 4000)
        # )

    def val_dataloader(self):
        return DataLoader(
            self.valid_dataset, 
            num_workers=self.num_workers, 
            shuffle=False,
            batch_size=self.valid_batch_size,
        )
        #     collate_fn=self.collate_fn,
        #     batch_sampler=BatchSampler(self.valid_token_nums, 4000)
        # )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset, 
            num_workers=self.num_workers, 
            shuffle=False,
            batch_size=self.test_batch_size,
        )

# %%
import argparse

# Create the parser
parser = argparse.ArgumentParser(
    description="Training Polymer Property Predictor"
)

parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--PLM-name", type=str, choices=["PolyNC", "PolyBERT"], required=True)
parser.add_argument("--valid-split-idx", type=int, choices=[0, 1, 2, 3, 4], required=True)
parser.add_argument("--label-name", type=str, choices=["Tg", "Rg", "FFV", "Tc", "Density", "Adsorption"], required=True)
parser.add_argument("--split-ood", action="store_true")

# Parse the arguments from the command line
args = parser.parse_args()

seed = args.seed #730007773
seed_everything(seed)

device = "cuda" if torch.cuda.is_available() else "cpu"

MAX_LABEL_DICT = {
    "Tg": 500,
    "Rg": 40,
    "FFV": 1,
    "Tc": 1,
    "Density": 2,
    "Adsorption": 200,
    "pIC50": 10,
}

EMBED_DIM_DICT = {
    "PolyNC": 768,
    "PolyBERT": 600,
}

PLM_name = args.PLM_name #"PolyNC" 
# PLM_name = "PolyBERT"

data_dir = f"./data-{PLM_name}"

label_name = args.label_name #"Density" #"Adsorption"
MAX_LABEL = MAX_LABEL_DICT[label_name]
EMBED_DIM = EMBED_DIM_DICT[PLM_name]

valid_split_idx = args.valid_split_idx #0

# %%
datamodule = PolyEmbedDataModule(
    data_dir=data_dir, 
    label_name=label_name, 
    valid_split_idx=valid_split_idx, 
    max_label=MAX_LABEL,
    embed_dim=EMBED_DIM,
    split_ood=args.split_ood)

# %%
from lightning_uq_box.models.fc_resnet import FCResNet
from lightning_uq_box.uq_methods import DeterministicRegression, LaplaceRegression

network = FCResNet(
    input_dim=EMBED_DIM,
    features=256,
    depth=8,
    num_outputs=1,
    dropout_rate=0.5,
    activation="elu",
)

# %%
deterministic_model = DeterministicRegression(
    model=network,
    optimizer=partial(torch.optim.Adam, lr=1e-3),
    loss_fn=torch.nn.MSELoss(),
)

# %%
ckpt_save_dir = os.path.join(f"./ckpts-LA", f"seed-{seed}", PLM_name, label_name)

# %%
# logger = CSVLogger(os.path.join(ckpt_save_dir, "logger_deterministic", f"valid_split_idx_{valid_split_idx}"))

# callback_list = [
#     callbacks.ModelCheckpoint(
#         dirpath=os.path.join(ckpt_save_dir, f"saved_models_deterministic", f"valid_split_idx_{valid_split_idx}"),
#         filename=f"ckpt",
#         monitor="val_loss",
#         verbose=False,
#         save_top_k=1, #cfg.num_ckpts,
#         save_weights_only=False,
#         save_last=True,
#         every_n_epochs=1, #cfg.save_every_n_epochs,
#     )
# ]

# from lightning import Trainer

# trainer = Trainer(
#     accelerator="gpu",
#     max_epochs=500,
#     logger=logger,
#     log_every_n_steps=1,
#     callbacks=callback_list,
# )

# %%
# trainer.fit(deterministic_model, datamodule)

# %% [markdown]
# # Evaluate Deterministic

# %%
deterministic_model.load_state_dict(
    torch.load(
        os.path.join(
            ckpt_save_dir, 
            f"saved_models_deterministic", 
            f"valid_split_idx_{valid_split_idx}", 
            f"ckpt.ckpt"))['state_dict']
    )

# %%
datamodule.prepare_data()
datamodule.setup("test")

# %%
pred_data = {}
pred_data['target'] = []
deterministic_model.eval()
deterministic_model.to(device)
with torch.no_grad():
    for batch in tqdm(datamodule.test_dataloader()):
        output = deterministic_model.predict_step(batch['input'].to(device))

        for key, value in output.items():
            if key in pred_data:
                pred_data[key].append(value.cpu())
            else:
                pred_data[key] = []
                pred_data[key].append(value.cpu())
        
        pred_data['target'].append(batch['target'])

for key, value in pred_data.items():
    pred_data[key] = torch.stack(value, dim=0).squeeze().numpy()

# %%
y = x = np.linspace(min(pred_data['target'])-0.05, max(pred_data['target'])+0.05, 1000)

import matplotlib.pyplot as plt 
plt.figure(figsize=(4,4))
plt.scatter(pred_data['target'], pred_data['pred'], color='green')
plt.plot(x, y, color='red')
plt.ylabel("Predictions")
plt.xlabel("Targets")
plt.show()

import pickle

result_save_dir = f"./Predictions_{PLM_name}_seed_{seed}"
os.makedirs(result_save_dir, exist_ok=True)

with open(os.path.join(result_save_dir, f'deterministic_{label_name}_{valid_split_idx}.pkl'), 'wb') as outfile:
    pickle.dump(pred_data, outfile)#, default_flow_style=True)

# %% [markdown]
# # Fit Laplace

# %%
from laplace import Laplace

la = Laplace(
    deterministic_model.model,
    "regression",
    subset_of_weights="last_layer",
    hessian_structure="full",
    sigma_noise=0.4,
)


laplace_model = LaplaceRegression(laplace_model=la, tune_prior_precision=True)

from lightning import Trainer

la_trainer = Trainer(
    accelerator="gpu",
    logger=False,
)

# %%
class PolyEmbedLADataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = self.dataset[idx]
        feature = np.mean(data['features'], axis=0, dtype=np.float32)
        label = np.array([data['label']], dtype=np.float32)
        return feature, label

# %%
la_dataset = PolyEmbedLADataset(datamodule.train_data)
la_dataloader = DataLoader(dataset=la_dataset, batch_size=1, shuffle=True)

# %%
la.fit(train_loader=la_dataloader)

# %%
n_la_epochs = 50
log_prior, log_sigma = torch.ones(1, requires_grad=True), torch.ones(1, requires_grad=True)
hyper_optimizer = torch.optim.Adam([log_prior, log_sigma], lr=1e-1)
for i in range(n_la_epochs):
    hyper_optimizer.zero_grad()
    neg_marglik = - la.log_marginal_likelihood(log_prior.exp(), log_sigma.exp())
    neg_marglik.backward()
    hyper_optimizer.step()

# %% [markdown]
# # Evaluate Laplace

# %%
datamodule.prepare_data()
datamodule.setup("test")

# %%
pred_data = {}
pred_data['target'] = []
pred_data['pred'] = []
pred_data['unc'] = []
laplace_model.eval()
laplace_model.to(device)
with torch.no_grad():
    for batch in tqdm(datamodule.test_dataloader()):
        f_mu, f_var = la(batch['input'].to(device))
        
        pred_data['target'].append(batch['target'])
        pred_data['pred'].append(f_mu.cpu())
        pred_data['unc'].append(f_var.cpu())

for key, value in pred_data.items():
    pred_data[key] = torch.stack(value, dim=0).squeeze().numpy()

# %%
y = x = np.linspace(min(pred_data['target'])-0.05, max(pred_data['target'])+0.05, 1000)

plt.figure(figsize=(4,4))
plt.scatter(pred_data['target'], pred_data['pred'], color='green')
plt.plot(x, y, color='red')
plt.ylabel("Predictions")
plt.xlabel("Targets")
plt.show()

result_save_dir = f"./Predictions_{PLM_name}_seed_{seed}"
os.makedirs(result_save_dir, exist_ok=True)

with open(os.path.join(result_save_dir, f'la_{label_name}_{valid_split_idx}.pkl'), 'wb') as outfile:
    pickle.dump(pred_data, outfile)#, default_flow_style=True)
