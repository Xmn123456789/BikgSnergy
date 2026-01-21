import scipy.sparse as sp
import warnings
import numpy as np
import torch
from torch.utils.data import Dataset, _utils
import os

class RecoDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset


    def __getitem__(self, idx):
        drug1_indices = self.dataset[idx, 0]
        drug2_indices = self.dataset[idx, 1]
        cell_indices = self.dataset[idx, 2]
        labels = self.dataset[idx, 3]
        return drug1_indices, drug2_indices, cell_indices, labels

    def __len__(self):
        return len(self.dataset)


