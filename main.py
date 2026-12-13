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
from utils import  load_pretrained_hub_models, get_dataloader_input_size, plot_losses, make_exp_path

tf.keras.callbacks.TerminateOnNaN()
tf.config.list_physical_devices('GPU')

import pandas as pd 

import pickle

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
from data import Multimodal3DIdent, Modality, DeMuReFusionConfig, DeMuReMIFusionConfig, TrainConfig, ModalityType, load_configs, save_configs, load_train_config, collate_multimodal_fn
from evaluation import run_eval_to_csv_and_plot



from torch.utils.data import DataLoader

parser = argparse.ArgumentParser(description='DeMuRe Fusion')
parser.add_argument('--data_dir', default="/Users/moritz/Downloads/m3di")
parser.add_argument('--config_path', default="/Users/moritz/Documents/Uni/Master/3./multimodal learning/project/warmup/config.json")
parser.add_argument('--cache_path', default=None)

def main():
    print("TensorFlow:", tf.__version__)
    print("Physical devices:", tf.config.list_physical_devices())
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    config_path = Path(args.config_path)
    cache_path = Path(args.cache_path) if type(args.cache_path) is str else None

    print(config_path, flush=True)
    print("load encoder")
    encoder_1, encoder_2 = load_pretrained_hub_models(
        "dinov2_base",
        "bert_small_en_uncased"
    )
    
    print("load decoder")
    decoder_1, decoder_2 = DINOv2EmbeddingDecoder(), BERTEmbeddingDecoder()

    
    train_config = load_train_config(config_path)
    batch_size = train_config.batch_size
    warmup_size = train_config.warmup_batch_size
    experiment_path = train_config.experiment_path
    # Load data
    print("load data")
    print(data_dir) 


    # warmup size is the size where uncached data fits into the gpu 
    # batch size is the size where just the ids are loaded and the cached representations are used 
    # therefore results in a much bigger batch size 
    trainset = Multimodal3DIdent(data_dir, mode="train", modality_names= (ModalityType.IMAGE.value, ModalityType.TEXT.value))
    valset = Multimodal3DIdent(data_dir, mode="val", modality_names= (ModalityType.IMAGE.value, ModalityType.TEXT.value))
    testset = Multimodal3DIdent(data_dir, mode="test", modality_names= (ModalityType.IMAGE.value, ModalityType.TEXT.value))
    
    train_warmup_loader = DataLoader(trainset, batch_size=warmup_size,  shuffle=False, drop_last=False, collate_fn=collate_multimodal_fn)
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=False, drop_last=False, collate_fn=collate_multimodal_fn)
    val_warmup_loader = DataLoader(valset, batch_size=warmup_size,  shuffle=False, drop_last=False, collate_fn=collate_multimodal_fn)
    val_loader = DataLoader(valset, batch_size=batch_size, shuffle=False, drop_last=False, collate_fn=collate_multimodal_fn)
    test_loader = DataLoader(testset, batch_size=warmup_size, shuffle=False, drop_last=False, collate_fn=collate_multimodal_fn)
    
    input_dims = get_dataloader_input_size(train_loader)
    print(input_dims)


    m1 = Modality(
        name=ModalityType.IMAGE.value,
        encoder=encoder_1,
        decoder=decoder_1,
        zm_size=600,
        input_shape=input_dims[ModalityType.IMAGE.value],
        representation_fn=dino_cls
    )
    
    m2 = Modality(
        name=ModalityType.TEXT.value,
        encoder=encoder_2,
        decoder=decoder_2,
        zm_size=600,
        input_shape=input_dims[ModalityType.TEXT.value],
        representation_fn=bert_pooled
    )
    modalities = {
            ModalityType.IMAGE.value: m1,
            ModalityType.TEXT.value: m2
    }

    fusion_config,_ = load_configs(config_path, modalities)
    fusion_config.ckpt_path = experiment_path / "checkpoints"

    experiment_path = make_exp_path(experiment_path)

    run(fusion_config,
        train_config,
        experiment_path,
        train_warmup_loader,
        train_loader,
        val_warmup_loader, 
        val_loader, 
        test_loader,
        cache_path
        )
    

def run(fusion_config: DeMuReFusionConfig,
        train_config: TrainConfig,
        experiment_path: Path,
        train_warmup_loader: DataLoader,
        train_loader: DataLoader,
        val_warmup_loader: DataLoader, 
        val_loader: DataLoader, 
        test_loader: DataLoader,
        cache_dir: Path = None) -> pd.DataFrame: 

    
    print("build model", flush=True)
    print(fusion_config.modalities, type(fusion_config.modalities))
    model = build_model(fusion_config, len(train_loader.dataset), len(val_loader.dataset))

    train_loader.dataset.skip_raw_data = model.warmup_caches(
        train_warmup_loader,
        save_path=experiment_path / "checkpoints",
        load_path=cache_dir,
        is_val=False
        )
    val_loader.dataset.skip_raw_data = model.warmup_caches(
        val_warmup_loader,
        save_path=experiment_path / "checkpoints",
        load_path=cache_dir,
        is_val=True
    )
    
    print(f"trainset cached: {train_loader.dataset.skip_raw_data}, valset cached: {val_loader.dataset.skip_raw_data}")

    dec_loss, enc_loss, shared_loss, modality_loss, val_dec_loss, val_enc_loss, val_shared_loss, val_mod_loss = model.train(train_loader,
                                                                                                                            val_loader,
                                                                                                                            train_config)

    train_loader.dataset.skip_raw_data = False
    val_loader.dataset.skip_raw_data = False

    plot_losses(out_path=experiment_path / "plots",
                modality_loss=modality_loss, 
                shared_loss=shared_loss,
                enc_loss=enc_loss, 
                val_mod_loss=val_mod_loss,
                val_enc_loss=val_enc_loss,
                val_shared_loss=val_shared_loss)
    print("load checkpoint for inference")
    model.load_from_checkpoint()

    # dict with modality specific representations z_m, z_s per sample 
    # z_s = outputs[modality][idx][shared] as numpy array 
    print("get train outputs and save to disk")
    train_outputs = model.get_encoder_outputs(train_warmup_loader)
    with open(experiment_path / "checkpoints" / "train_output_reps.pkl", "wb") as f: 
        pickle.dump(train_outputs, f)

    # print("get test outputs and save to disk")
    # test_outputs = model.get_encoder_outputs(test_loader)
    # with open(experiment_path / "checkpoints" / "test_output_reps.pkl", "wb") as f: 
    #     pickle.dump(test_outputs, f)

    # print("get val outputs and save to disk")
    # val_outputs = model.get_encoder_outputs(val_loader)
    # with open(experiment_path / "checkpoints" / "val_output_reps.pkl", "wb") as f: 
    #     pickle.dump(val_outputs, f) 


    # df_results = run_eval_to_csv_and_plot(
    #             train_outputs=train_outputs,
    #             test_outputs=test_outputs,
    #             train_loader=train_loader,
    #             test_loader=test_loader,
    #             factors=["object_shape", "text_phrasing", "spotlight_pos"],
    #             csv_path=str(experiment_path / "plots" / "disentanglement_results.csv"),
    #             plot_path=str(experiment_path / "plots" / "disentanglement_plot.png")
    #         )
    
    # print(df_results.to_string(index=False))

    # return df_results



if __name__=="__main__": 
    main()
