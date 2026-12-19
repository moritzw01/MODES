from fusion import build_model, DeMuReFusion, DeMuReFusionMI
from data import (Multimodal3DIdent,
                  Modality,
                  DeMuReFusionConfig,
                  DeMuReMIFusionConfig,
                  TrainConfig,
                  ModalityType,
                  load_configs,
                  save_configs,
                  load_train_config,
                  collate_multimodal_fn
)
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
from utils import load_pretrained_hub_models, get_dataloader_input_size, make_exp_path

import argparse
from pathlib import Path 

import tensorflow as tf
from torch.utils.data import DataLoader

import numpy as np
parser = argparse.ArgumentParser(description='DeMuRe Fusion')
parser.add_argument('--data_dir', default="/home/apxye/multimodal/ID3/m3di")
parser.add_argument('--config_path', default="/home/apxye/multimodal/ID3/exp/new_tokenizer/modes/4096/150iter/config.json")
parser.add_argument('--cache_path', default="/home/apxye/multimodal/ID3/cache")
parser.add_argument("--iter_round", type=int, required=True)
parser.add_argument(
    "--stage", choices=["extract", "probe", "all"], default="all"
)

import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd  # Falls du rows am Ende als CSV speichern möchtest
import tensorflow as tf
from torch.utils.data import DataLoader

from data import (
    Multimodal3DIdent,
    Modality,
    DeMuReFusionConfig,
    ModalityType,
    load_configs,
    load_train_config,
    collate_multimodal_fn,
)
from evaluation import _extract_single_split, phenotype_predictor
from models import (
    dino_cls,
    bert_pooled,
    BERTEmbeddingDecoder,
    DINOv2EmbeddingDecoder,
)
from utils import load_pretrained_hub_models, get_dataloader_input_size, make_exp_path

parser = argparse.ArgumentParser(description="DeMuRe Fusion")
parser.add_argument("--data_dir", default="/home/apxye/multimodal/ID3/m3di")
parser.add_argument("--config_path", default="/home/apxye/multimodal/ID3/exp/new_tokenizer/modes/4096/150iter/config.json")
parser.add_argument("--cache_path", default="/home/apxye/multimodal/ID3/cache")
parser.add_argument("--iter_round", type=int, required=True)
parser.add_argument("--stage", choices=["extract", "probe", "all"], default="all")


def run_extract_stage(
    config_path: Path,
    cache_path: Path | None,
    iter_round: int,
    train_config: TrainConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    results_file: Path,
):
    """Stage 1: Lädt Encoder/Decoder, extrahiert Repräsentationen und speichert sie."""
    print("=== STAGE 1: EXTRACT ===", flush=True)
    print("load encoder")
    encoder_1, encoder_2 = load_pretrained_hub_models(
        "dinov2_base",
        "bert_small_en_uncased"
    )

    print("load decoder")
    decoder_1, decoder_2 = DINOv2EmbeddingDecoder(), BERTEmbeddingDecoder()

    input_dims = get_dataloader_input_size(train_loader)
    print(input_dims)

    m1 = Modality(
        name=ModalityType.IMAGE.value,
        encoder=encoder_1,
        decoder=decoder_1,
        zm_size=600,
        input_shape=input_dims[ModalityType.IMAGE.value],
        representation_fn=dino_cls,
    )

    m2 = Modality(
        name=ModalityType.TEXT.value,
        encoder=encoder_2,
        decoder=decoder_2,
        zm_size=600,
        input_shape=input_dims[ModalityType.TEXT.value],
        representation_fn=bert_pooled,
    )
    modalities = {
        ModalityType.IMAGE.value: m1,
        ModalityType.TEXT.value: m2,
    }

    fusion_config, _ = load_configs(config_path, modalities)
    fusion_config.ckpt_path = train_config.experiment_path / "checkpoints"
    make_exp_path(train_config.experiment_path)

    results = get_results_from_ckpt(
        fusion_config,
        train_loader,
        val_loader,
        test_loader,
        iter_round,
        False,
        cache_dir=cache_path,
    )

    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, "wb") as f:
        pickle.dump(results, f)
    print(f"Saved outputs to disk: {results_file}")
    
    return results, fusion_config


import os
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader
from evaluation import _extract_single_split, phenotype_predictor


def _run_single_probe(
    group_name: str,
    factor: str,
    metric_name: str,
    mod: str,
    rep_type: str,
    X_train_sub,
    X_test_sub,
    Y_train_sub,
    Y_test_sub,
    regression_phenos: list,
):
    """Wird parallel auf den einzelnen CPU-Kernen ausgeführt."""
    res = phenotype_predictor(
        X_train=X_train_sub,
        X_test=X_test_sub,
        Y_train=Y_train_sub,
        Y_test=Y_test_sub,
        phenotypes=[factor],
        regression_phenos=regression_phenos,
    )
    return {
        "Group": group_name,
        "Factor": factor,
        "Metric": metric_name,
        "Source": mod,
        "Representation": rep_type,
        "Train_Score": float(np.mean(res[factor][0])),
        "Test_Score": float(np.mean(res[factor][1])),
    }


def run_probe_stage(
    results: dict,
    train_loader: DataLoader,
    test_loader: DataLoader,
    output_csv_path: Path,
    masked: bool
):
    # Liest exakt die 16 Kerne aus, die Slurm zugewiesen hat
    n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 16))
    print(f"=== STAGE 2: PROBE (Parallel mit {n_jobs} CPU-Kernen) ===", flush=True)

    factor_groups = {
        "shared": ["object_shape", "object_ypos", "object_xpos", "object_zpos"],
        "text_specific": ["object_color_index", "text_phrasing"],
        "image_specific": [
            "object_alpharot",
            "object_betarot",
            "spotlight_pos",
            "object_color",
            "spotlight_color",
            "background_color",
        ],
    }
    regression_phenos = [
        "object_alpharot",
        "object_betarot",
        "spotlight_pos",
        "object_color",
        "spotlight_color",
        "background_color",
        "object_zpos"
    ]

    modalities = list(results["train"].keys())
    rep_types = ["shared", "specific", "both"]

    # 1. Alle 72 Aufgaben in einer Liste sammeln
    tasks = []
    for group_name, group in factor_groups.items():
        X_train, Y_train = _extract_single_split(results["train"], train_loader, group, masked = masked)
        X_test, Y_test = _extract_single_split(results["test"], test_loader, group, masked = masked)

        for factor in group:
            y_tr_np = Y_train[factor].to_numpy()
            y_te_np = Y_test[factor].to_numpy()

            n_classes = len(np.unique(y_tr_np))
            if factor in regression_phenos:
                metric_name = "R²"
            elif n_classes == 2:
                metric_name = "ROC-AUC"
            else:
                metric_name = "Accuracy"

            for mod in modalities:
                for rep_type in rep_types:
                    tasks.append(
                        delayed(_run_single_probe)(
                            group_name=group_name,
                            factor=factor,
                            metric_name=metric_name,
                            mod=mod,
                            rep_type=rep_type,
                            X_train_sub=X_train[mod][rep_type],
                            X_test_sub=X_test[mod][rep_type],
                            Y_train_sub=y_tr_np,
                            Y_test_sub=y_te_np,
                            regression_phenos=regression_phenos,
                        )
                    )

    print(f"Starte {len(tasks)} Tasks auf {n_jobs} Kernen...", flush=True)

    # 2. Alle Aufgaben gleichzeitig auf 16 Kernen berechnen
    rows = Parallel(n_jobs=n_jobs, backend="multiprocessing", verbose=10)(tasks)

    # 3. Ergebnisse als CSV speichern
    df_results = pd.DataFrame(rows)
    df_results.to_csv(output_csv_path, index=False)
    print(f"Probe results saved to: {output_csv_path}", flush=True)
    return df_results



def main():
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    config_path = Path(args.config_path)
    cache_path = Path(args.cache_path) if args.cache_path is not None else None
    iter_round = args.iter_round

    print(config_path, flush=True)
    fusion_config, train_config = load_configs(config_path, {})
    batch_size = train_config.batch_size
    warmup_size = train_config.warmup_batch_size
    ckpt_path = train_config.experiment_path / "checkpoints"
    
    # Pfad für die gespeicherten Repräsentationen (inkl. iter_round, damit nichts überschrieben wird)
    results_file = ckpt_path / f"results_iter_{iter_round}.pkl"
    probe_csv_file = ckpt_path / f"probe_results_iter_{iter_round}.csv"

    # Dataloader werden in beiden Stages für IDs/Labels bzw. Batches benötigt
    print("load data:", data_dir)
    trainset = Multimodal3DIdent(data_dir, mode="train", modality_names=(ModalityType.IMAGE.value, ModalityType.TEXT.value))
    valset = Multimodal3DIdent(data_dir, mode="val", modality_names=(ModalityType.IMAGE.value, ModalityType.TEXT.value))
    testset = Multimodal3DIdent(data_dir, mode="test", modality_names=(ModalityType.IMAGE.value, ModalityType.TEXT.value))

    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=False, drop_last=False, collate_fn=collate_multimodal_fn)
    val_loader = DataLoader(valset, batch_size=batch_size, shuffle=False, drop_last=False, collate_fn=collate_multimodal_fn)
    test_loader = DataLoader(testset, batch_size=warmup_size, shuffle=False, drop_last=False, collate_fn=collate_multimodal_fn)

    results = None


    if args.stage in ["extract", "all"]:
        results, fusion_config = run_extract_stage(
            config_path=config_path,
            cache_path=cache_path,
            iter_round=iter_round,
            train_config=train_config,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            results_file=results_file,
        )


    if args.stage in ["probe", "all"]:
        if results is None:
            if not results_file.exists():
                raise FileNotFoundError(
                    f"Konnte {results_file} nicht finden! Bitte führe zuerst '--stage extract' aus."
                )
            print(f"Lade gespeicherte Repräsentationen aus {results_file}...")
            with open(results_file, "rb") as f:
                results = pickle.load(f)

        masked = fusion_config.mask

        run_probe_stage(
            results=results,
            train_loader=train_loader,
            test_loader=test_loader,
            output_csv_path=probe_csv_file,
            masked = masked
        )


# Deine bestehenden Hilfsfunktionen (get_results_from_dir, get_results_from_ckpt) folgen hier...


from evaluation import _extract_single_split,phenotype_predictor

def linear_probe(
        fusion_config: DeMuReFusionConfig,
        train_loader: DataLoader,
        test_loader: DataLoader,
        val_loader: DataLoader,
        iter_round: int,
        extra_enc_training: bool,
        cache_dir: Path
        ):
    
    factor_groups = {
        "shared": ["object_shape","object_ypos","object_xpos", "object_zpos"],
        "text_specific": ["object_color_index", "text_phrasing"],
        "image_specific": ["object_alpharot", "object_betarot", "spotlight_pos", "object_color", "spotlight_color", "background_color"]
    }
    # train and val loader use cached backbone, therefore use the  batch size 
    results = get_results_from_ckpt(
        fusion_config,
        train_loader,
        val_loader,
        test_loader,
        iter_round,
        extra_enc_training,
        cache_dir=cache_dir
    )
    with open(fusion_config.ckpt_path / "results.pkl", "wb") as f: 
        pickle.dump(results, f)
    print("saved outputs to disk")
    regression_phenos = ["object_alpharot", "object_betarot", "spotlight_pos", "object_color", "spotlight_color", "background_color"]



    modalities = list(results["train"].keys())
    mod1, mod2 = modalities, modalities
    rep_types = ["shared", "specific", "both"]

    rows = []
    for group_name, group in factor_groups.items():
        X_train, Y_train = _extract_single_split(results["train"], train_loader, group)
        X_test, Y_test = _extract_single_split(results["test"], test_loader, group)
        for factor in group: 
            n_classes = len(np.unique(Y_train[factor].to_numpy()))
            if factor in regression_phenos:
                metric_name = "R²"
            elif n_classes == 2:
                metric_name = "ROC-AUC"
            
            else:
                metric_name = "Accuracy"

            

            for mod in modalities:
                for rep_type in rep_types:
                    res = phenotype_predictor(
                        X_train=X_train[mod][rep_type], 
                        X_test=X_test[mod][rep_type], 
                        Y_train=Y_train[factor].to_numpy(), 
                        Y_test=Y_test[factor].to_numpy(), 
                        phenotypes=[factor],
                        regression_phenos=regression_phenos
                    )
                    rows.append({
                        "Factor": factor,
                        "Metric": metric_name,
                        "Source": mod,
                        "Representation": rep_type,
                        "Train_Score": float(np.mean(res[factor][0])),
                        "Test_Score": float(np.mean(res[factor][1])),
                    })

import pickle

def get_results_from_dir(output_dir: Path): 
    results = {}

    # Die drei erwarteten Dateien durchgehen und laden
    for split in ["train", "val", "test"]:
        file_path = output_dir / f"{split}_output_reps.pkl"
        if file_path.exists():
            with open(file_path, "rb") as f:
                results[split] = pickle.load(f)

    return results 


def get_results_from_ckpt(
        fusion_config,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        iter_round: int,
        enc_extra_training :bool,
        cache_dir: Path
    ):
    
    model = build_model(fusion_config, len(train_loader.dataset), len(val_loader.dataset))
    model.load_from_tf_checkpoint(iter_round, enc_extra_training)

    # z_s = outputs[modality][idx][rep_type] as numpy array
    train_loader.dataset.skip_raw_data = model.load_warmup_caches(cache_dir, is_val=False)
    train_outputs = model.get_encoder_outputs(train_loader)
    val_loader.dataset.skip_raw_data = model.load_warmup_caches(cache_dir, is_val=True)
    val_outputs = model.get_encoder_outputs(val_loader)
    
    # needs locking of the encoder since cache is not tracking the test data 
    model.lock_encoders()
    test_outputs = model.get_encoder_outputs(test_loader)

    return {
        "train": train_outputs,
        "val": val_outputs,
        "test": test_outputs
    }


    



if __name__=="__main__": 
    main()


# def main(): 
#     """
#     1. loads the model from the config and a checkpoint 
#     2. loads the saved representations or calculates them with the loaded embedder 
#     3. runs evalutaion on all 3 groups of latents, averages the results and returns the results 
    
    
#     """
#     # print("TensorFlow:", tf.__version__)
#     # print("Physical devices:", tf.config.list_physical_devices())
#     # print("GPUs:", tf.config.list_physical_devices("GPU"))
#     args = parser.parse_args()
#     data_dir = Path(args.data_dir)
#     config_path = Path(args.config_path)
#     cache_path = Path(args.cache_path) if args.cache_path is not None else None
#     iter_round = args.iter_round

#     print(config_path, flush=True)
#     print("load encoder")
#     encoder_1, encoder_2 = load_pretrained_hub_models(
#         "dinov2_base",
#         "bert_small_en_uncased"
#     )

#     print("load decoder")
#     decoder_1, decoder_2 = DINOv2EmbeddingDecoder(), BERTEmbeddingDecoder()


#     train_config = load_train_config(config_path)
#     batch_size = train_config.batch_size
#     warmup_size = train_config.warmup_batch_size
#     experiment_path = train_config.experiment_path
#     # Load data
#     print("load data")
#     print(data_dir) 


#     # warmup size is the size where uncached data fits into the gpu 
#     # batch size is the size where just the ids are loaded and the cached representations are used 
#     # therefore results in a much bigger batch size 
#     trainset = Multimodal3DIdent(data_dir, mode="train", modality_names= (ModalityType.IMAGE.value, ModalityType.TEXT.value))
#     valset = Multimodal3DIdent(data_dir, mode="val", modality_names= (ModalityType.IMAGE.value, ModalityType.TEXT.value))
#     testset = Multimodal3DIdent(data_dir, mode="test", modality_names= (ModalityType.IMAGE.value, ModalityType.TEXT.value))
#     # train and val use cached backbone representations 
#     train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=False, drop_last=False, collate_fn=collate_multimodal_fn)
#     val_loader = DataLoader(valset, batch_size=batch_size, shuffle=False, drop_last=False, collate_fn=collate_multimodal_fn)
#     test_loader = DataLoader(testset, batch_size=warmup_size, shuffle=False, drop_last=False, collate_fn=collate_multimodal_fn)

#     input_dims = get_dataloader_input_size(train_loader)
#     print(input_dims)


#     m1 = Modality(
#         name=ModalityType.IMAGE.value,
#         encoder=encoder_1,
#         decoder=decoder_1,
#         zm_size=600,
#         input_shape=input_dims[ModalityType.IMAGE.value],
#         representation_fn=dino_cls
#     )

#     m2 = Modality(
#         name=ModalityType.TEXT.value,
#         encoder=encoder_2,
#         decoder=decoder_2,
#         zm_size=600,
#         input_shape=input_dims[ModalityType.TEXT.value],
#         representation_fn=bert_pooled
#     )
#     modalities = {
#             ModalityType.IMAGE.value: m1,
#             ModalityType.TEXT.value: m2
#     }

#     fusion_config,_ = load_configs(config_path, modalities)
#     fusion_config.ckpt_path = experiment_path / "checkpoints"

#     experiment_path = make_exp_path(experiment_path)

#     linear_probe(
#         fusion_config,
#         train_loader,
#         test_loader,
#         val_loader,
#         iter_round,
#         False,
#         cache_path
#     )
