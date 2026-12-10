
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from torch.utils.data import DataLoader
import tensorflow as tf
import numpy as np
import random
import keras_hub
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment as linear_assignment
from sklearn.metrics import confusion_matrix

from pathlib import Path
import numpy as np

import keras 
from data import MultiModalSample


def make_exp_path(experiment_path: Path) -> Path: 
    experiment_path.mkdir(parents=True, exist_ok=True)
    chck = experiment_path / "checkpoints"
    plots = experiment_path / "plots"
    logs = experiment_path / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    chck.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)

    return experiment_path


def to_torch_cpu(x):
    # 
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    # convert tf tensor in torch tensor on cpu 
    return torch.from_numpy(keras.ops.convert_to_numpy(x)).cpu()


def plot_losses(out_path: Path, modality_loss, shared_loss, enc_loss): 
    _, axs = plt.subplots(1,3, figsize=(12, 4))
    axs[0].plot(modality_loss)
    axs[0].set_title("modality-specific training loss")
    axs[1].plot(shared_loss)
    axs[1].set_title("shared training loss")
    axs[2].plot(enc_loss)
    axs[2].set_title("Encoder training loss")
    plt.tight_layout()
    plt.savefig(out_path / "train_curves.pdf")



def collate_multimodal_fn(batch: list[MultiModalSample]):

    collated_data = {}
    
    collated_data["id"] = torch.tensor(
        [item.idx for item in batch],
        dtype=torch.long
    )

    if batch[0].modalities is None: 
        return collated_data["id"] 

    for mod in batch[0].mod_names:

        modality_data = batch[0].modalities[mod].data

        if isinstance(modality_data, dict):
            collated_data[mod] = {
                key: torch.stack([
                    item.modalities[mod].data[key]
                    for item in batch
                ])
                for key in modality_data
            }

        else:
            collated_data[mod] = torch.stack([
                item.modalities[mod].data
                for item in batch
            ])

    return collated_data

def get_dataloader_input_size(dataloader: DataLoader):
    """
    Returns the input shape of each modality in the first batch.
    """
    batch = next(iter(dataloader))

    input_dims = {}
    for mod, data in batch.items():

        if isinstance(data, dict):
            input_dims[mod] = {
                key: tensor.shape[1:]
                for key, tensor in data.items()
            }

        else:
            input_dims[mod] = data.shape[1:]

    return input_dims

def print_sample_shapes(item, prefix=""):
    """
    Durchläuft ein Sample (Dict, Liste, Tensor etc.) rekursiv 
    und gibt die Shapes aller enthaltenen PyTorch-Tensoren aus.
    """
    if isinstance(item, dict):
        for key, value in item.items():
            print_sample_shapes(value, prefix=f"{prefix}.{key}" if prefix else key)
    elif isinstance(item, (list, tuple)):
        for i, value in item.items() if hasattr(item, 'items') else enumerate(item):
            print_sample_shapes(value, prefix=f"{prefix}[{i}]")
    elif torch.is_tensor(item):
        print(f"  {prefix}: {item.shape}")
    else:
        print(f"  {prefix}: {type(item)} (kein Tensor)")


def load_pretrained_hub_models(encoder_preset_1,
                               encoder_preset_2): 
    encoder1 = keras_hub.models.DINOV2Backbone.from_preset(
            encoder_preset_1
        )
    encoder2 = keras_hub.models.BertBackbone.from_preset(
        encoder_preset_2
    )
    return encoder1, encoder2



def cluster_test(df, n_clusters=5, original_modality="ecg"):
    all_labels = {}
    if original_modality=="ecg":
        kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init="auto").fit(np.vstack(df["z_baseline_ecg"]))
        all_labels["ground_truth"] = kmeans.labels_
        z_m = np.concatenate([np.vstack(df["zm_ecg"]), np.vstack(df["zs_ecg"])], -1)
        kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init="auto").fit(z_m)
        all_labels["z"] = kmeans.labels_
        kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init="auto").fit(np.vstack(df["zm_mri"]))
        all_labels["zm_other"] = kmeans.labels_
    elif original_modality=="mri":
        kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init="auto").fit(np.vstack(df["z_baseline_mri"]))
        all_labels["ground_truth"] = kmeans.labels_
        z_m = np.concatenate([np.vstack(df["zm_mri"]), np.vstack(df["zs_mri"])], -1)
        kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init="auto").fit(z_m)
        all_labels["z"] = kmeans.labels_
        kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init="auto").fit(np.vstack(df["zm_ecg"]))
        all_labels["zm_other"] = kmeans.labels_
    s1 = hungarian_match(all_labels["ground_truth"], all_labels["z"], n_clusters)
    s2 = hungarian_match(all_labels["ground_truth"], all_labels["zm_other"], n_clusters)
    return [s1, s2]


def hungarian_match(y, y_hat, n_clusters):   
    cm = confusion_matrix(y, y_hat, labels=np.arange(n_clusters))  # the ij'th element is the number of class i predicted as class
    row_ind, col_ind = linear_assignment(cm, maximize=True)
    mapping = {}
    for true_labels in np.unique(y):
        mapping[int(true_labels)] = col_ind[int(true_labels)]
    mapped_scores = np.copy(y_hat)
    for (gt_z, pred_z) in mapping.items():
        mapped_scores[y_hat == pred_z] = gt_z
    return (mapped_scores==y).mean() 