import nltk.redos
nltk.redos.DEFAULT_TIMEOUT = None
import sys
import os
import numpy as np
import argparse
import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import tensorflow as tf
import json
import keras 
from pathlib import Path
import matplotlib.pyplot as plt
import random
import seaborn as sns
sns.set_theme

from fusion import DeMuReFusion, DeMuReFusionMI, build_model
from utils import collate_multimodal_fn, load_pretrained_hub_models, get_dataloader_input_size, plot_losses

tf.keras.callbacks.TerminateOnNaN()
tf.config.list_physical_devices('GPU')

import pandas as pd 


import keras_hub

from models import (BERTDecoder,
                    DINOv2Decoder,
                    dino_cls,
                    dino_mean,
                    bert_cls,
                    bert_pooled,
                    BertMeanPoolingAdapter,
                    BertPooledAdapter,
                    CLSAdapter,
                    MeanPoolingAdapter,
                    BERTEmbeddingDecoder,
                    DINOv2EmbeddingDecoder
)
from data import Multimodal3DIdent, Modality, DeMuReFusionConfig, DeMureMIFusionConfig, TrainConfig, ModalityType
from evaluation import run_eval_to_csv_and_plot



from torch.utils.data import DataLoader

parser = argparse.ArgumentParser(description='DeMuRe Fusion')
parser.add_argument('--log_path', default='/home/apxye/multimodal/ID3/logs/out.txt')
parser.add_argument('--plot_path', default='/home/apxye/multimodal/ID3/plots')
parser.add_argument('--ckpt_path', default='/home/apxye/multimodal/ID3/checkpoints')
parser.add_argument('--data_dir', default="/Users/moritz/Downloads/m3di")
parser.add_argument('--zm_size', default=400, type=int)
parser.add_argument('--zs_size', default=600, type=int)
parser.add_argument('--beta', default=1e-6)
parser.add_argument('--gamma', default=1)
parser.add_argument('--n_samples', default=1000, type=int)
parser.add_argument('--n_epochs', default=10, type=int)
parser.add_argument('--iter_count', default=10, type=int)
parser.add_argument('--modality_names', nargs='+', default=['M1', 'M2'])
parser.add_argument('--model', default='default')


def main():
    args = parser.parse_args()

    print("load encoder")
    encoder_1, encoder_2 = load_pretrained_hub_models(
        "dinov2_base",
        "bert_small_en_uncased"
    )
    
    print("load decoder")
    decoder_1, decoder_2 = DINOv2EmbeddingDecoder(), BERTEmbeddingDecoder()

    batch_size = 2

    # Load data
    print("load data")
    data_dir = Path("/Users/moritz/Downloads/m3di")
    print(data_dir) 
    #trainset = Multimodal3DIdent(data_dir, mode="train", modality_names= (ModalityType.IMAGE.value, ModalityType.TEXT.value))
    valset = Multimodal3DIdent(data_dir, mode="val", modality_names= (ModalityType.IMAGE.value, ModalityType.TEXT.value))
    testset = Multimodal3DIdent(data_dir, mode="test", modality_names= (ModalityType.IMAGE.value, ModalityType.TEXT.value))
    #train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=False, drop_last=False, collate_fn=collate_multimodal_fn)
    valid_loader = DataLoader(valset, batch_size=batch_size, shuffle=False, drop_last=False, collate_fn=collate_multimodal_fn)
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, drop_last=False, collate_fn=collate_multimodal_fn)
    train_loader = valid_loader
    input_dims = get_dataloader_input_size(train_loader)
    print(input_dims)
    # Train the dissentangler 
    m1 = Modality(
        name=ModalityType.IMAGE.value,
        encoder=encoder_1,
        decoder=decoder_1,
        zm_size=600,
        input_shape=input_dims[ModalityType.IMAGE.value],
        representation_fn=dino_cls
    )

    m2 = Modality(
        name=ModalityType.IMAGE.value,
        encoder=encoder_2,
        decoder=decoder_2,
        zm_size=600,
        input_shape=input_dims[ModalityType.TEXT.value],
        representation_fn=bert_pooled
    )
    experiment_path = Path("")
    experiment_path.mkdir(parents=True, exist_ok=True)
    chck = experiment_path / "checkpoints"
    plots = experiment_path / "plots"
    logs = experiment_path / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    chck.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    fusion_config = DeMuReFusionConfig(
        modalities = {
                ModalityType.IMAGE.value: m1,
                ModalityType.TEXT.value: m2
        },
        shared_size=400, 
        mask=True, 
        beta=1, 
        gamma=1, 
        ckpt_path= experiment_path / "checkpoints"
    )
    train_config = TrainConfig(
        batch_size=batch_size
    )
    run(fusion_config,
        train_config,
        experiment_path,
        train_loader, 
        valid_loader, 
        test_loader
        )
    

def run(fusion_config: DeMuReFusionConfig,
        train_config: TrainConfig,
        experiment_path: Path,
        train_loader: DataLoader, 
        val_loader: DataLoader, 
        test_loader: DataLoader) -> pd.DataFrame: 

    
    print("build model", flush=True)
    model = build_model(fusion_config, len(train_loader.dataset))

    dec_loss, enc_loss, shared_loss, modality_loss = model.train(train_loader, train_config)

    plot_losses(experiment_path=experiment_path,
                modality_loss=modality_loss, 
                shared_loss=shared_loss,
                enc_loss=enc_loss)
    print("load checkpoint for inference")
    model.load_from_checkpoint()

    # dict with modality specific representations z_m, z_s per sample 
    # z_s = outputs[modality][idx][shared] as numpy array 
    print("get train outputs")
    train_outputs = model.get_encoder_outputs(train_loader)
    print("get test outputs")
    test_outputs = model.get_encoder_outputs(test_loader)
    
    df_results = run_eval_to_csv_and_plot(
                train_outputs=train_outputs,
                test_outputs=test_outputs,
                train_loader=train_loader,
                test_loader=test_loader,
                factors=["object_shape", "text_phrasing", "spotlight_pos"],
                csv_path=str(experiment_path / "plots" / "disentanglement_results.csv"),
                plot_path=str(experiment_path / "plots" / "disentanglement_plot.png")
            )
    
    print(df_results.to_string(index=False))

    return df_results



if __name__=="__main__": 
    main()
