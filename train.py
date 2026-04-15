#!/usr/bin/env python3

from collections import defaultdict
import copy
import csv
import enum
import json
import logging
import math
import os
import pickle
import random
import sys
import warnings

import asciichartpy
import torch
import torch_geometric as tg
import pytorch_lightning as pl
try:
    import lightning.pytorch.utilities.rank_zero as rank_zero
except ImportError:
    import pytorch_lightning.utilities.rank_zero as rank_zero
from sklearn.metrics import average_precision_score
import matplotlib.pyplot as plt
from rdkit import Chem
import numpy as np

class ConfigEnum(enum.Enum):
    def __str__(self):
        return self.name
class BgcRepresentationType(ConfigEnum):
    InhibitBgc = 0
    Pfam2Vec = 1
    EsmCambrian = 2
    BigCarp = 3
class ProdRepresentationType(ConfigEnum):
    InhibitMol = 0
    Graph = 1
    MolFormer = 2
    ChemBERTa = 3
class SpecRepresentationType(ConfigEnum):
    InhibitSpec = 0
    DreaMS = 1
    Binned = 2
class LossFunctionType(ConfigEnum):
    Contrastive = 0
    AlignmentToBGC = 1
    AlignmentToSpec = 2
    AlignmentToMol = 3
    NPair = 4
    InfoNCE = 5

class BgcSpecMolDataset(torch.utils.data.Dataset):
    def __init__(self, bgc_representation, prod_representation, spec_representation,
                 normal_eval, is_test_set=False, split=-1, # normal_eval is used to train/test on MIBiG with cross-validation
                 bgcs_to_exclude=None): # when not in normal_eval, this excludes specific BGCs and trains model on everything else
        data_path = 'data/cached-dataset'
        if bgc_representation == BgcRepresentationType.InhibitBgc:
            data_path += '-nobgc'
        elif bgc_representation == BgcRepresentationType.Pfam2Vec:
            data_path += '-pfam'
        elif bgc_representation == BgcRepresentationType.EsmCambrian:
            data_path += '' # default
        elif bgc_representation == BgcRepresentationType.BigCarp:
            data_path += '-bigcarp'
        else:
            assert False
        if spec_representation == SpecRepresentationType.InhibitSpec:
            data_path += '-nospec'
        elif spec_representation == SpecRepresentationType.DreaMS:
            data_path += '' # default
        elif spec_representation == SpecRepresentationType.Binned:
            data_path += '-binned'
        else:
            assert False
        data_path += '-dataset.json'
        if not os.path.isfile(data_path):
            items = list(self._prepare_items(bgc_representation, spec_representation))
            with open(data_path, 'w') as f:
                serialized_items = []
                for item in items:
                    s_item = copy.copy(item)
                    if 'bgc_embed' in item:
                        s_item['bgc_embed'] = item['bgc_embed'].tolist()
                    if 'spec_embed' in item:
                        s_item['spec_embed'] = item['spec_embed'].tolist()
                    serialized_items.append(s_item)
                json.dump(serialized_items, f)
        else:
            with open(data_path, 'r') as f:
                items = json.load(f)
            for item in items:
                if 'bgc_embed' in item:
                    item['bgc_embed'] = torch.tensor(item['bgc_embed'])
                if 'spec_embed' in item:
                    item['spec_embed'] = torch.tensor(item['spec_embed'])
                if 'test' in item:
                    del item['test'] # no longer used

        if prod_representation == ProdRepresentationType.MolFormer:
            with open('data/molformer-embeds.json', 'r') as f:
                mol_embeds = json.load(f) # smiles: molformer tensor
        elif prod_representation == ProdRepresentationType.ChemBERTa:
            with open('data/chemberta-embeds.json', 'r') as f:
                mol_embeds = json.load(f)
        else:
            mol_embeds = None

        if normal_eval:
            # Reserve 10% of the BGCs for testing and select a specific split
            bgc_names = set()
            for item in items:
                bgc_names.add(item['bgc_name'])
            bgc_names = sorted(bgc_names)
            random.seed(123)
            random.shuffle(bgc_names)
            test_num_bgcs = round(len(bgc_names) / 10)
            assert 0 <= split < 10
            offset = test_num_bgcs * split
            test_bgc_names = set(bgc_names[offset:(offset+test_num_bgcs)])

        self.items = []
        for item in items:
            if normal_eval:
                is_test_item = item['bgc_name'] in test_bgc_names
                if is_test_set != is_test_item:
                    continue
            else:
                if item['bgc_name'] in bgcs_to_exclude:
                    continue

            if prod_representation == ProdRepresentationType.InhibitMol:
                pass
            elif prod_representation == ProdRepresentationType.Graph:
                item['prod_mol'] = self.smi_to_graph(item['prod_smi'])
            elif prod_representation == ProdRepresentationType.MolFormer or \
                 prod_representation == ProdRepresentationType.ChemBERTa:
                item['prod_embed'] = torch.tensor(mol_embeds[item['prod_smi']])
            else:
                assert False
            self.items.append(item)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]

    @staticmethod
    def smi_to_graph(smi):
        mol = Chem.MolFromSmiles(smi)
        data = tg.utils.from_rdmol(mol)
        if False: # Adds element types to node features, but wasn't helpful
            node_features = torch.zeros((mol.GetNumAtoms(), 1 + len(CHEM_ELEMS_SMALL))) # feature 0 for unknown elements
            for atom in mol.GetAtoms():
                try:
                    i = 1 + CHEM_ELEMS_SMALL.index(atom.GetSymbol())
                except ValueError:
                    i = 0
                node_features[atom.GetIdx()][i] = 1 # from_rdmol() enumerates atoms in the same order
            return tg.data.Data(x=torch.cat((data.x, node_features), 1), edge_index=data.edge_index)
        else:
            return tg.data.Data(x=data.x.float(), edge_index=data.edge_index)

    @staticmethod
    def _prepare_items(bgc_representation, spec_representation):
        if spec_representation == SpecRepresentationType.DreaMS or \
           spec_representation == SpecRepresentationType.Binned:
            with open('data/spectra.json', 'r') as f:
                d = json.load(f)
                spec_tracking = d['tracking'] # spectrum index: (smiles index, collision energy)
                spec_smiles = d['smiles'] # list of smiles

            if spec_representation == SpecRepresentationType.DreaMS:
                with open('data/spectra-embed.json', 'r') as f:
                    spec_embeddings = json.load(f) # list of spectra embeddings
            else: # Binned
                with open('data/spectra-binned.json', 'r') as f:
                    spec_embeddings = json.load(f) # list of spectra embeddings
            for spec_idx in range(len(spec_embeddings)):
                spec_embeddings[spec_idx] = torch.tensor(spec_embeddings[spec_idx])
            assert len(spec_embeddings) == len(spec_tracking)

        if bgc_representation == BgcRepresentationType.InhibitBgc:
            bgc_embeddings = None
        elif bgc_representation == BgcRepresentationType.Pfam2Vec:
            bgc_embeddings = {}
            with open('data/pfam2vec_bgc_data.tsv', 'r') as f:
                for row in csv.DictReader(f, delimiter='\t'):
                    bgc_embeddings[row['identifier']] = torch.tensor(json.loads(row['features']))
        elif bgc_representation == BgcRepresentationType.EsmCambrian:
            with open('data/features-mibig-average.json', 'r') as f:
                bgc_embeddings = json.load(f) # BGC name: ESM embedding vector
            for bgc_name in bgc_embeddings.keys():
                bgc_embeddings[bgc_name] = torch.tensor(bgc_embeddings[bgc_name])
        elif bgc_representation == BgcRepresentationType.BigCarp:
            bgc_embeddings = {}
            with open('data/mibig_embeddings.pkl', 'rb') as f:
                df = pickle.load(f)
            for row in df.itertuples(index=False):
                bgc_embeddings[row.mibig_id] = torch.tensor(row.features)
        else:
            assert False

        with open('data/bgcs-mibig.json', 'r') as f:
            bgcs = json.load(f) # BGC name: {'compounds': list of smiles, ...}

        for bgc_name in bgcs.keys():
            for smi in bgcs[bgc_name]['compounds']:
                if bgc_embeddings is not None:
                    try:
                        bgc_embed = bgc_embeddings[bgc_name]
                    except KeyError:
                        print(bgc_name, 'No BGC embedding found')
                        continue
                else:
                    bgc_embed = None

                if spec_representation == SpecRepresentationType.InhibitSpec:
                    spec_embed = None
                elif spec_representation == SpecRepresentationType.DreaMS or \
                     spec_representation == SpecRepresentationType.Binned:
                    try:
                        smi_idx = spec_smiles.index(smi)
                    except ValueError:
                        print(bgc_name, 'SMILES not found in spectra embeddings')
                        continue

                    if spec_representation == SpecRepresentationType.DreaMS:
                        # Average embeddings of all spectra with this smi_idx (which would be spectra under the 5 collision energies)
                        spec_embed = torch.zeros_like(spec_embeddings[0])
                        spec_count = 0
                        for spec_idx, (spec_smi_idx, spec_coll_energy) in enumerate(spec_tracking):
                            if spec_smi_idx == smi_idx:
                                spec_embed += spec_embeddings[spec_idx]
                                spec_count += 1
                        if spec_count == 0:
                            print(bgc_name, 'No spectra embeddings found')
                            continue
                        spec_embed /= spec_count
                    else: # Binned
                        # spec_embeddings are actually binned spectra in this representation, concatenate them under the 5 collision energies
                        spec_embeds = {} # collision energy: spec_embed for that energy
                        for spec_idx, (spec_smi_idx, spec_coll_energy) in enumerate(spec_tracking):
                            if spec_smi_idx == smi_idx:
                                assert spec_coll_energy not in spec_embeds # each collision energy appears once
                                spec_embeds[spec_coll_energy] = spec_embeddings[spec_idx]
                        if len(spec_embeds) == 0:
                            print(bgc_name, 'No spectra embeddings found')
                            continue
                        spec_embed = torch.cat(tuple(spec_embeds[coll_energy] for coll_energy in sorted(spec_embeds)))
                else:
                    assert False

                item = {
                    'bgc_name': bgc_name,
                    'prod_smi': smi, # used to construct molecule graph and track products during eval
                }
                if bgc_embed is not None:
                    item['bgc_embed'] = bgc_embed
                if spec_embed is not None:
                    item['spec_embed'] = spec_embed
                yield item

def collate_fn(items):
    batch = {}
    if 'prod_mol' in items[0]:
        batch['prod_mol'] = tg.data.Batch.from_data_list([item['prod_mol'] for item in items])
        assert len(batch['prod_mol']) == len(items) # if there are empty graphs, from_data_list() will skip them and misalign everything

    for key in items[0].keys():
        if key not in batch: # if not already handled by custom collate above, use default
            batch[key] = torch.utils.data.default_collate([item[key] for item in items])

    return batch

class MetricTracker:
    def __init__(self, metric_names, count):
        self.metrics = {}
        for name in metric_names:
            self.metrics[name] = {
                'values': [float('nan')] * count,
                'next_sum': 0,
                'next_count': 0,
            }
        self.count = count
        self.min_value = float('+inf')
        self.max_value = float('-inf')
        self.color_map = [asciichartpy.blue, asciichartpy.yellow, asciichartpy.green, asciichartpy.red, asciichartpy.magenta]

    def add(self, name, amount):
        if isinstance(amount, torch.Tensor):
            amount = amount.item()
        self.metrics[name]['next_sum'] += amount
        self.metrics[name]['next_count'] += 1

    def advance(self):
        for data in self.metrics.values():
            if data['next_count'] > 0:
                data['values'].append(data['next_sum'] / data['next_count'])
            else:
                data['values'].append(float('nan'))
            if len(data['values']) > self.count:
                data['values'].pop(0)
            data['next_sum'] = 0
            data['next_count'] = 0

    def plot(self):
        print('\033[1A\x1b[2K' * (15 + 4))
        series = []
        colors = []
        legend = []
        for metric_idx, (name, data) in enumerate(self.metrics.items()):
            if data['values']:
                series.append(data['values'])
                colors.append(self.color_map[metric_idx % len(self.color_map)])
                legend.append(name)
        self.min_value = min(self.min_value, min(filter(math.isfinite, [j for i in series for j in i])))
        self.max_value = max(self.max_value, max(filter(math.isfinite, [j for i in series for j in i])))
        print(asciichartpy.plot(series, {'colors': colors, 'legend': legend,
                                         'min': self.min_value, 'max': self.max_value, 'height': 15}))
        print()

class BgcSpectrumMolModel(pl.LightningModule):
    def __init__(self, example_item, spec_representation, loss_fn_type):
        super().__init__()
        self.history = MetricTracker(['train_loss', 'val_loss',
                'bgc_mol_loss', 'bgc_spec_loss', 'mol_spec_loss'], 70)
        self.loss_fn_type = loss_fn_type

        if loss_fn_type == LossFunctionType.AlignmentToBGC:
            # Keep BGC embedding as is, align everything else to it
            assert 'bgc_embed' in example_item
            embedding_size = example_item['bgc_embed'].shape[0]
        elif loss_fn_type == LossFunctionType.AlignmentToSpec:
            assert 'spec_embed' in example_item
            embedding_size = example_item['spec_embed'].shape[0]
        elif loss_fn_type == LossFunctionType.AlignmentToMol:
            assert 'prod_embed' in example_item
            assert 'prod_mol' not in example_item # we want to use the exact embedding, not learn a GNN
            embedding_size = example_item['prod_embed'].shape[0]
        else:
            embedding_size = 512

        if loss_fn_type == LossFunctionType.AlignmentToBGC:
            self.bgc_encoder = torch.nn.Identity()
        elif 'bgc_embed' in example_item:
            self.bgc_encoder = torch.nn.Sequential(
                torch.nn.Linear(example_item['bgc_embed'].shape[0], 1024),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.4),
                torch.nn.Linear(1024, 1024),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.4),
                torch.nn.Linear(1024, embedding_size)
            )
        else:
            self.bgc_encoder = None

        if loss_fn_type == LossFunctionType.AlignmentToSpec:
            self.spec_encoder = torch.nn.Identity()
        elif 'spec_embed' in example_item and spec_representation == SpecRepresentationType.Binned: # binned spectra, 3-4 layers
            self.spec_encoder = torch.nn.Sequential(
                torch.nn.Linear(example_item['spec_embed'].shape[0], 4096),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.4),
                torch.nn.Linear(4096, 2048),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.4),
                torch.nn.Linear(2048, 1024),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.4),
                torch.nn.Linear(1024, 1024),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.4),
                torch.nn.Linear(1024, embedding_size)
            )
        elif 'spec_embed' in example_item: # general spectra embeddings
            self.spec_encoder = torch.nn.Sequential(
                torch.nn.Linear(example_item['spec_embed'].shape[0], 1024),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.4),
                torch.nn.Linear(1024, 1024),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.4),
                torch.nn.Linear(1024, embedding_size)
            )
        else:
            self.spec_encoder = None

        if loss_fn_type == LossFunctionType.AlignmentToMol:
            self.mol_encoder = torch.nn.Identity()
        elif 'prod_mol' in example_item: # use a GNN to embed the product molecule
            self.mol_encoder = tg.nn.Sequential('x, edge_index, batch', [
                (tg.nn.GCNConv(example_item['prod_mol'].x.shape[1], 64), 'x, edge_index -> x'),
                torch.nn.ReLU(),
                (tg.nn.GCNConv(64, 128), 'x, edge_index -> x'),
                torch.nn.ReLU(),
                (tg.nn.GCNConv(128, 256), 'x, edge_index -> x'),
                (tg.nn.global_max_pool, 'x, batch -> x'),
                torch.nn.Linear(256, 1024),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.3),
                torch.nn.Linear(1024, embedding_size)
            ])
        elif 'prod_embed' in example_item: # we already have a product embedding, only use an NN for the encoder
            self.mol_encoder = torch.nn.Sequential(
                torch.nn.Linear(example_item['prod_embed'].shape[0], 1024),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.4),
                torch.nn.Linear(1024, 1024),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.4),
                torch.nn.Linear(1024, embedding_size)
            )
        else:
            self.mol_encoder = None

        # Learnable temperature parameter
        self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, batch):
        bgc_view = self.bgc_encoder(batch['bgc_embed']) if self.bgc_encoder else None
        spec_view = self.spec_encoder(batch['spec_embed']) if self.spec_encoder else None
        if isinstance(self.mol_encoder, tg.nn.Sequential):
            mol_view = self.mol_encoder(batch['prod_mol'].x, batch['prod_mol'].edge_index, batch['prod_mol'].batch)
        elif self.mol_encoder:
            mol_view = self.mol_encoder(batch['prod_embed'])
        else:
            mol_view = None
        return (batch['bgc_name'], bgc_view, spec_view, mol_view)

    def _step(self, batch, log_history=False):
        bgc_names, bgc_view, spec_view, mol_view = self.forward(batch)
        loss = 0

        # Clamp temperature for stability
        temperature = torch.clamp(self.logit_scale.exp(), min=0.01, max=100.0)

        if self.loss_fn_type == LossFunctionType.Contrastive:
            if mol_view is not None:
                l = self._contrastive_loss(bgc_view, mol_view, 1.0 / temperature)[0]
                if log_history:
                    self.history.add('bgc_mol_loss', l)
                loss += l
            if spec_view is not None:
                l = self._contrastive_loss(bgc_view, spec_view, 1.0 / temperature)[0]
                if log_history:
                    self.history.add('bgc_spec_loss', l)
                loss += l
            if spec_view is not None and mol_view is not None:
                l = self._contrastive_loss(mol_view, spec_view, 1.0 / temperature)[0]
                if log_history:
                    self.history.add('mol_spec_loss', l)
                loss += l

        elif self.loss_fn_type == LossFunctionType.InfoNCE:
            N = len(batch['bgc_name'])

            if mol_view is not None:
                # Build positive mask for BGC->Mol
                # Two samples are positive if they share the same BGC
                positive_mask = torch.zeros((N, N), dtype=torch.bool, device=bgc_view.device)
                for i in range(N):
                    for j in range(N):
                        if batch['bgc_name'][i] == batch['bgc_name'][j] and batch['bgc_name'][i] != '':
                            positive_mask[i, j] = True

                l = self._infoNCE_multi_positive(bgc_view, mol_view, positive_mask, tau=1.0/temperature)
                if log_history:
                    self.history.add('bgc_mol_loss', l)
                loss += l

            if spec_view is not None:
                # Build positive mask for BGC->Spec
                # Spec is tied to molecule, so use bgc_name for matching
                positive_mask = torch.zeros((N, N), dtype=torch.bool, device=bgc_view.device)
                for i in range(N):
                    for j in range(N):
                        if batch['bgc_name'][i] == batch['bgc_name'][j] and batch['bgc_name'][i] != '':
                            positive_mask[i, j] = True

                l = self._infoNCE_multi_positive(bgc_view, spec_view, positive_mask, tau=1.0/temperature)
                if log_history:
                    self.history.add('bgc_spec_loss', l)
                loss += l

            if spec_view is not None and mol_view is not None:
                # Build positive mask for Mol->Spec
                # Mol and Spec should match by prod_smi (same molecule)
                positive_mask = torch.zeros((N, N), dtype=torch.bool, device=mol_view.device)
                for i in range(N):
                    for j in range(N):
                        if batch['prod_smi'][i] == batch['prod_smi'][j]:
                            positive_mask[i, j] = True

                l = self._infoNCE_multi_positive(mol_view, spec_view, positive_mask, tau=1.0/temperature)
                if log_history:
                    self.history.add('mol_spec_loss', l)
                loss += l

        elif self.loss_fn_type == LossFunctionType.AlignmentToBGC:
            if mol_view is not None:
                l = torch.nn.functional.mse_loss(mol_view, bgc_view)
                if log_history:
                    self.history.add('bgc_mol_loss', l)
                loss += l
            if spec_view is not None:
                l = torch.nn.functional.mse_loss(spec_view, bgc_view)
                if log_history:
                    self.history.add('bgc_spec_loss', l)
                loss += l

        elif self.loss_fn_type == LossFunctionType.AlignmentToSpec:
            l = torch.nn.functional.mse_loss(bgc_view, spec_view)
            if log_history:
                self.history.add('bgc_spec_loss', l)
            loss += l
            if mol_view is not None:
                l = torch.nn.functional.mse_loss(mol_view, spec_view)
                if log_history:
                    self.history.add('mol_spec_loss', l)
                loss += l

        elif self.loss_fn_type == LossFunctionType.AlignmentToMol:
            l = torch.nn.functional.mse_loss(bgc_view, mol_view)
            if log_history:
                self.history.add('bgc_mol_loss', l)
            loss += l
            if spec_view is not None:
                l = torch.nn.functional.mse_loss(spec_view, mol_view)
                if log_history:
                    self.history.add('mol_spec_loss', l)
                loss += l

        elif self.loss_fn_type == LossFunctionType.NPair:
            if mol_view is not None:
                l = self._npair_loss(bgc_view, mol_view, alpha=5.0)
                if log_history:
                    self.history.add('bgc_mol_loss', l)
                loss += l

            if spec_view is not None:
                l = self._npair_loss(bgc_view, spec_view, alpha=5.0)
                if log_history:
                    self.history.add('bgc_spec_loss', l)
                loss += l

            if spec_view is not None and mol_view is not None:
                l = self._npair_loss(mol_view, spec_view, alpha=5.0)
                if log_history:
                    self.history.add('mol_spec_loss', l)
                loss += l

        return loss

    def training_step(self, batch, batch_idx):
        loss = self._step(batch)
        self.log('train_loss', loss, on_step=True, prog_bar=True, batch_size=len(batch['bgc_name']))
        self.history.add('train_loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._step(batch, log_history=True)
        self.log('val_loss', loss, on_step=True, prog_bar=True, batch_size=len(batch['bgc_name'])) # early stopping
        self.history.add('val_loss', loss)
        return loss

    def on_validation_epoch_end(self):
        self.history.advance()
        self.history.plot()

    def test_step(self, batch, batch_idx):
        assert False

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=7e-5)

    # Input: batch of views v1 (batch size x embedding size), v2; contrastive temperature tau
    # Output: contr_loss, cong_loss, noncong_loss
    # https://github.com/HassounLab/MVP/blob/main/mvp/utils/loss.py
    @staticmethod
    def _contrastive_loss(v1, v2, tau=1.0):
        v1_norm = torch.norm(v1, dim=1, keepdim=True)
        v2_norm = torch.norm(v2, dim=1, keepdim=True)

        v2T = torch.transpose(v2, 0, 1)

        inner_prod = torch.matmul(v1, v2T)

        v2_normT = torch.transpose(v2_norm, 0, 1)

        norm_mat = torch.matmul(v1_norm, v2_normT)

        loss_mat = torch.div(inner_prod, norm_mat)

        loss_mat = loss_mat * (1/tau)

        loss_mat = torch.exp(loss_mat)

        numerator = torch.diagonal(loss_mat)
        numerator = torch.unsqueeze(numerator, 0)

        Lv1_v2_denom = torch.sum(loss_mat, dim=1, keepdim=True)
        Lv1_v2_denom = torch.transpose(Lv1_v2_denom, 0, 1)
        #Lv1_v2_denom = Lv1_v2_denom - numerator

        Lv2_v1_denom = torch.sum(loss_mat, dim=0, keepdim=True)
        #Lv2_v1_denom = Lv2_v1_denom - numerator

        Lv1_v2 = torch.div(numerator, Lv1_v2_denom)

        Lv1_v2 = -1 * torch.log(Lv1_v2)
        Lv1_v2 = torch.mean(Lv1_v2)

        Lv2_v1 = torch.div(numerator, Lv2_v1_denom)

        Lv2_v1 = -1 * torch.log(Lv2_v1)
        Lv2_v1 = torch.mean(Lv2_v1)

        return Lv1_v2 + Lv2_v1 , torch.mean(numerator), torch.mean(Lv1_v2_denom+Lv2_v1_denom)

    @staticmethod
    def _infoNCE_multi_positive(
        v1, v2,
        positive_mask,        # [N, N] boolean
        tau=0.07,
        margin=0.0,           # Set to 0 by default, can tune if needed
        hard_k=32
    ):
        """
        InfoNCE loss with multi-positive support.
        v1, v2: [N, D] embeddings
        positive_mask[i, j] = True if j is a true positive for i
        """
        N = v1.size(0)

        # Normalize (critical for cosine similarity)
        v1 = torch.nn.functional.normalize(v1, dim=1)
        v2 = torch.nn.functional.normalize(v2, dim=1)

        # Cosine similarity [N, N]
        sim = torch.matmul(v1, v2.T)

        # Apply margin to positives (optional, usually 0)
        if margin > 0:
            sim = sim - margin * positive_mask.float()

        # Scale by temperature
        sim = sim / tau

        # Identify negatives (non-positives)
        negative_mask = ~positive_mask

        # Mask out positives from negative similarities
        neg_sim = sim.masked_fill(positive_mask, float('-inf'))

        # Hard-negative mining: select top-k hardest negatives
        k = min(hard_k, negative_mask.sum(dim=1).min().item())
        if k > 0:
            hard_neg, _ = torch.topk(neg_sim, k=k, dim=1)  # [N, k]
        else:
            # Fallback if no negatives available
            hard_neg = torch.full((N, 1), float('-inf'), device=v1.device)

        # Get positive similarities for each anchor
        # positive_mask may have multiple True values per row
        pos_sims_list = []
        for i in range(N):
            pos_indices = positive_mask[i].nonzero(as_tuple=True)[0]
            if len(pos_indices) > 0:
                pos_sims_list.append(sim[i, pos_indices])
            else:
                # No positives for this anchor (shouldn't happen in normal cases)
                pos_sims_list.append(torch.tensor([float('-inf')], device=v1.device))

        # Compute loss for each anchor
        losses = []
        for i in range(N):
            # Sum of exp(positive similarities)
            pos_exp_sum = torch.exp(pos_sims_list[i]).sum()

            # Sum of exp(hard negative similarities)
            neg_exp_sum = torch.exp(hard_neg[i]).sum()

            # InfoNCE loss: -log(sum(exp(pos)) / (sum(exp(pos)) + sum(exp(neg))))
            loss_i = -torch.log(pos_exp_sum / (pos_exp_sum + neg_exp_sum + 1e-8))
            losses.append(loss_i)

        return torch.stack(losses).mean()

    @staticmethod
    def _npair_loss(v1, v2, alpha=5.0):
        """
        Symmetric N-pair loss between two views.
        v1, v2: [N, D]
        """
        # Normalize for cosine similarity
        v1 = torch.nn.functional.normalize(v1, dim=1)
        v2 = torch.nn.functional.normalize(v2, dim=1)

        # Cosine similarity matrix [N, N]
        sim = torch.matmul(v1, v2.T)

        # Positive similarities (diagonal)
        pos = torch.diagonal(sim)  # [N]

        # BGC-anchored (v1 -> v2)
        # log(1 + sum_j exp(alpha * (sim_ij - sim_ii)))
        loss_v1 = torch.log1p(
            torch.sum(
                torch.exp(alpha * (sim - pos.unsqueeze(1))),
                dim=1
            ) - torch.exp(torch.zeros_like(pos))  # remove self term
        )

        # Mol-anchored (v2 -> v1) == transpose
        loss_v2 = torch.log1p(
            torch.sum(
                torch.exp(alpha * (sim.T - pos.unsqueeze(1))),
                dim=1
            ) - torch.exp(torch.zeros_like(pos))
        )

        return 0.5 * (loss_v1.mean() + loss_v2.mean())


# https://github.com/Lightning-AI/pytorch-lightning/issues/21294#issuecomment-34107703
class TipFilter(logging.Filter):
    def filter(self, record):
        return "💡 Tip" not in record.getMessage()

def eval_retrieval(scenario, query_keys, get_correct_keys, get_candidate_keys, query_views, target_views):
    top_1 = 0
    top_5 = 0
    top_10 = 0
    for qk in query_keys:
        correct_keys = set(get_correct_keys(qk))
        candidate_keys = set(get_candidate_keys(qk))
        assert all(ck in candidate_keys for ck in correct_keys), 'All correct targets must be in the candidate set'

        query_view = query_views[qk]
        scores = {ck: torch.nn.functional.cosine_similarity(query_view, target_views[ck], dim=0).item()
                    for ck in candidate_keys}
        for score in scores.values():
            assert not math.isnan(score)
        ranking = list(candidate_keys)
        ranking.sort(key=lambda ck: scores[ck], reverse=True)

        if ranking[0] in correct_keys:
            top_1 += 1
        elif any(ck in correct_keys for ck in ranking[1:5]):
            top_5 += 1
        elif any(ck in correct_keys for ck in ranking[5:10]):
            top_10 += 1
    top_5 += top_1 # top 5 contains top 1
    top_10 += top_5 # top 10 contains top 5
    total = len(query_keys)
    print('%s,%d' % (scenario, total))
    print('Rank@1,%d,%.4f' % (top_1, top_1 / total))
    print('Rank@5,%d,%.4f' % (top_5, top_5 / total))
    print('Rank@10,%d,%.4f' % (top_10, top_10 / total))
    return {'scenario': scenario, 'total': total, 'top_1': top_1, 'top_5': top_5, 'top_10': top_10}

def dataset_export(dataset):
    export = []
    for item in dataset:
        export.append({
            'bgc_name': item['bgc_name'],
            'bgc_embed': item['bgc_embed'].tolist(),
            'spec_embed': item['spec_embed'].tolist(),
            'mol_smi': item['prod_smi']
        })
    return export

if __name__ == '__main__':
    pl.seed_everything(123, workers=True)
    torch.set_float32_matmul_precision('high')
    rank_zero.rank_zero_module.log.addFilter(TipFilter())
    # https://github.com/Lightning-AI/pytorch-lightning/blob/79ffe50/src/lightning/pytorch/trainer/connectors/logger_connector/logger_connector.py#L77
    warnings.filterwarnings('ignore', message='^Starting from v1.9.0')

    SPLIT_FINAL_MODEL             = 200
    config_split = int(sys.argv[1]) # 0 through 9 for MIBiG; special constants for other splits

    config_bgc_representation = BgcRepresentationType.Pfam2Vec
    config_prod_representation = ProdRepresentationType.Graph
    config_spec_representation = SpecRepresentationType.DreaMS
    config_loss = LossFunctionType.NPair

    # the script is operated by the runner, load the config string and save the results
    if len(sys.argv) > 2:
        vals = sys.argv[2].split('_')
        config_bgc_representation = BgcRepresentationType[vals[0]]
        config_prod_representation = ProdRepresentationType[vals[1]]
        config_spec_representation = SpecRepresentationType[vals[2]]
        config_loss = LossFunctionType[vals[3]]
        run_name = '_'.join(vals) + '_Split%d' % config_split
        print(run_name)
        results_path = 'results/%s.json' % run_name
        if os.path.isfile(results_path):
            print('Already done')
            exit()
    else:
        run_name = None # manual run for debugging, won't save the results
    results = []

    if 0 <= config_split < 10: # MIBiG evaluation
        train_dataset, val_dataset = torch.utils.data.random_split(BgcSpecMolDataset(
            config_bgc_representation, config_prod_representation, config_spec_representation,
            normal_eval=True, is_test_set=False, split=config_split), [0.9, 0.1])
        test_dataset = BgcSpecMolDataset(
            config_bgc_representation, config_prod_representation, config_spec_representation,
            normal_eval=True, is_test_set=True, split=config_split)

    elif config_split == SPLIT_FINAL_MODEL:
        dataset = BgcSpecMolDataset(
            config_bgc_representation, config_prod_representation, config_spec_representation,
            normal_eval=False, bgcs_to_exclude=set())
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [0.9, 0.1])
        test_dataset = None

    else:
        assert False, 'Unknown split type'

    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=64, collate_fn=collate_fn, shuffle=True)
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=64, collate_fn=collate_fn)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=64, collate_fn=collate_fn)
    print('Dataset:', len(train_dataset), len(val_dataset), len(test_dataset) if test_dataset else None)
    print('\n' * 10) # so that the loss plot doesn't erase the printouts above

    model = BgcSpectrumMolModel(train_dataset[0], config_spec_representation, config_loss)

    callbacks = [pl.callbacks.EarlyStopping(monitor='val_loss', patience=10, mode='min')]
    trainer = pl.Trainer(accelerator='gpu',
                         devices=[0 if config_split < 5 else 1], # hebron
                         max_epochs=200,
                         log_every_n_steps=5,
                         val_check_interval=1.0,
                         callbacks=callbacks,
                         logger=False, enable_checkpointing=False)

    trainer.fit(model, train_dataloader, val_dataloader)

    if config_split == SPLIT_FINAL_MODEL:
        trainer.save_checkpoint('model.ckpt')

    elif 0 <= config_split < 10: # MIBiG evaluation
        bgc_views = {} if model.bgc_encoder else None # bgc_name: gene view embedding
        spec_views = {} if model.spec_encoder else None # mol_key: spectra view embedding
        mol_views = {} if model.mol_encoder else None # mol_key: mol view embedding
        smi_to_key = {} # smiles: inchi key
        model.eval()
        with torch.no_grad():
            for dataloader in [train_dataloader, val_dataloader, test_dataloader]:
                for batch in dataloader:
                    bgc_name, bgc_view, spec_view, mol_view = model.forward(batch)
                    if bgc_view is not None:
                        bgc_view = bgc_view.cpu()
                    if spec_view is not None:
                        spec_view = spec_view.cpu()
                    if mol_view is not None:
                        mol_view = mol_view.cpu()
                    for i in range(len(bgc_view)):
                        smi = batch['prod_smi'][i]
                        mol_key = Chem.inchi.MolToInchiKey(Chem.MolFromSmiles(smi))
                        if bgc_views is not None:
                            bgc_views[batch['bgc_name'][i]] = bgc_view[i]
                        if spec_views is not None:
                            spec_views[mol_key] = spec_view[i]
                        if mol_views is not None:
                            mol_views[mol_key] = mol_view[i]
                        smi_to_key[smi] = mol_key
        if bgc_views is not None:
            print('Total BGCs', len(bgc_views))
        if spec_views is not None:
            print('Total mols', len(spec_views))
        elif mol_views is not None:
            print('Total mols', len(mol_views))
        if mol_views is not None and spec_views is not None:
            assert len(mol_views) == len(spec_views), 'Every mol view must have a corresponding spec view'

        print('Split%d' % config_split, config_bgc_representation,
              config_prod_representation, config_spec_representation, config_loss)

        # BGC->Spec/Mol retrieval
        if bgc_views is not None:
            test_bgc_mol_keys = defaultdict(set) # bgc_name: list of product mol_keys
            for item in test_dataset:
                mol_key = smi_to_key[item['prod_smi']]
                test_bgc_mol_keys[item['bgc_name']].add(mol_key)

            if spec_views is not None:
                d = eval_retrieval('BGC->Spec',
                                   query_keys=test_bgc_mol_keys.keys(),
                                   get_correct_keys=lambda qk: test_bgc_mol_keys[qk],
                                   get_candidate_keys=lambda qk: spec_views.keys(), # all molecules
                                   query_views=bgc_views,
                                   target_views=spec_views)
                results.append(d)
            if mol_views is not None:
                d = eval_retrieval('BGC->Mol',
                                   query_keys=test_bgc_mol_keys.keys(),
                                   get_correct_keys=lambda qk: test_bgc_mol_keys[qk],
                                   get_candidate_keys=lambda qk: mol_views.keys(), # all molecules
                                   query_views=bgc_views,
                                   target_views=mol_views)
                results.append(d)

        # Spec/Mol->BGC retrieval
        if bgc_views is not None:
            test_mol_key_bgc_names = defaultdict(set) # mol_key: list of BGC names
            for item in test_dataset:
                mol_key = smi_to_key[item['prod_smi']]
                test_mol_key_bgc_names[mol_key].add(item['bgc_name'])

            if spec_views is not None:
                d = eval_retrieval('Spec->BGC',
                                   query_keys=test_mol_key_bgc_names.keys(),
                                   get_correct_keys=lambda qk: test_mol_key_bgc_names[qk],
                                   get_candidate_keys=lambda qk: bgc_views.keys(), # all BGCs
                                   query_views=spec_views,
                                   target_views=bgc_views)
                results.append(d)
            if mol_views is not None:
                d = eval_retrieval('Mol->BGC',
                                   query_keys=test_mol_key_bgc_names.keys(),
                                   get_correct_keys=lambda qk: test_mol_key_bgc_names[qk],
                                   get_candidate_keys=lambda qk: bgc_views.keys(), # all BGCs
                                   query_views=mol_views,
                                   target_views=bgc_views)
                results.append(d)

    else:
        assert False

    if run_name is not None:
        os.makedirs('results', exist_ok=True)
        with open(results_path, 'w') as f:
            json.dump(results, f)
    print('Done')
