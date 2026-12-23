from sklearn.linear_model import SGDClassifier, SGDRegressor
from data import Multimodal3DIdent

from torch.utils.data import DataLoader
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge, SGDClassifier, SGDRegressor, RidgeClassifierCV, RidgeClassifier
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold


import time
import numpy as np
import pandas as pd

                
import matplotlib.pyplot as plt


from sklearn.metrics import confusion_matrix, classification_report


def _extract_single_split(outputs: dict, dataloader: DataLoader, factors: tuple, masked: bool):
    """
    Liest die Latent-Repräsentationen aus `outputs` und die Ground-Truth-Faktoren
    direkt aus `dataloader.dataset.labels` (ohne Bilder von der Festplatte zu laden!).
    """
    dataset = getattr(dataloader, "dataset", dataloader)
    
    # make function subset safe 
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    
    modalities = list(outputs.keys())
    first_mod = modalities[0] if isinstance(modalities, (list, tuple)) else modalities
    sample_ids = sorted(outputs[first_mod].keys())

    z_dict = {mod: {"shared": [], "specific": [], "both": []} for mod in modalities}

    for sample_id in sample_ids:
        for mod in modalities:
            if masked:
                z_s = np.asarray(
                    outputs[mod][sample_id]["shared_masked"]
                ).reshape(-1)

                z_m = np.asarray(
                    outputs[mod][sample_id]["specific_masked"]
                ).reshape(-1)
            else:
                z_s = np.asarray(
                    outputs[mod][sample_id]["shared"]
                ).reshape(-1)

                z_m = np.asarray(
                    outputs[mod][sample_id]["specific"]
                ).reshape(-1)

            z_dict[mod]["shared"].append(z_s)
            z_dict[mod]["specific"].append(z_m)
            z_dict[mod]["both"].append(np.concatenate([z_m, z_s], axis=-1))

    for mod in modalities:
        for rep_type in ["shared", "specific", "both"]:
            z_dict[mod][rep_type] = np.stack(z_dict[mod][rep_type], axis=0)

    # Direkter Zugriff auf die DataFrames dataset.labels["z_image"] und dataset.labels["z_text"]
    z_image_df = dataset.labels["z_image"]
    z_text_df = dataset.labels["z_text"]

    y_cols = {}
    for factor in factors:
        if factor in z_image_df.columns:
            y_cols[factor] = z_image_df[factor].iloc[sample_ids].to_numpy()
        elif factor in z_text_df.columns:
            y_cols[factor] = z_text_df[factor].iloc[sample_ids].to_numpy()
        else:
            raise KeyError(
                f"Faktor '{factor}' weder in z_image ({list(z_image_df.columns)}) "
                f"noch in z_text ({list(z_text_df.columns)}) gefunden!"
            )

    return z_dict, pd.DataFrame(y_cols)


def predict_regression(X_train, X_test, Y_train, Y_test, n_pca=None): 
    predictor = make_pipeline(
        Ridge(alpha=1.0, solver="cholesky"),
    )
    if n_pca is not None and n_pca < X_train.shape[-1]:
        pca = PCA(n_components=n_pca)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)

    predictor.fit(X_train, Y_train)
    return predictor.predict(X_test), predictor.predict(X_train)


def predict_classification(X_train, X_test, Y_train, Y_test, n_pca=None, C=0.01):
    n_classes = len(np.unique(Y_train))
    
    if n_classes > 20:
        predictor = RidgeClassifier(alpha=1.0, class_weight="balanced")
    else:
        predictor = make_pipeline(
        RidgeClassifierCV(
            (0.001, 0.01, 0.1, 1),
            class_weight="balanced"
        )
    )
    if n_pca is not None and n_pca < X_train.shape[-1]:
        pca = PCA(n_components=n_pca)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)

    predictor.fit(X_train, Y_train)
    return predictor.predict(X_test), predictor.predict(X_train)


def compute_metrics(Y, Y_pred, is_regression: bool): 
    if is_regression: 
        return r2_score(Y, Y_pred)
    else: 
        return accuracy_score(Y, Y_pred)


def phenotype_predictor(X_train,
                        X_test,
                        Y_train,
                        Y_test,
                        phenotypes,
                        regression_phenos=("spotlight_pos",),
                        C=0.01,
                        mask=None,
                        n_pca=None): 
    phenotypes_scores = {}
    if mask is not None:
        if tf.reduce_sum(mask) == 0:
            for pheno in phenotypes:
                phenotypes_scores[pheno] = [[0.0], [0.0]]
            return phenotypes_scores
        X_test = np.take(X_test, np.argwhere(mask == 1)[:, 0], axis=1)
        X_train = np.take(X_train, np.argwhere(mask == 1)[:, 0], axis=1)

    for pheno in phenotypes:
        is_regression = pheno in regression_phenos
        start = time.perf_counter()
        print(f"starting with {pheno}", flush=True)
        if n_pca == 0 or X_train.shape[-1] == 0:
            phenotypes_scores[pheno] = [[0.0], [0.0]]
            continue
        
        if is_regression: 
            y_test_pred, y_train_pred = predict_regression(X_train, X_test, Y_train, Y_test, n_pca=n_pca)
        else:
            y_test_pred, y_train_pred = predict_classification(X_train, X_test, Y_train, Y_test, n_pca=n_pca, C=C)

        phenotypes_scores[pheno] = (
            compute_metrics(Y_train, y_train_pred, is_regression),
            compute_metrics(Y_test, y_test_pred, is_regression),
        )
        
        print(f"predicted {pheno}: {time.perf_counter() - start:.2f}s, {phenotypes_scores[pheno]}", flush=True)

    return phenotypes_scores

    
# def phenotype_predictor_lf(
#     X_train_1, Y_train_1, X_train_2, Y_train_2, phenotypes,
#     regression_phenos=("spotlight_pos",)
# ):
#     phenotypes_scores = {}
#     for pheno in phenotypes:
#         n_classes = len(np.unique(Y_train_1[pheno].to_numpy()))
#         is_regression = pheno in regression_phenos

#         # --- Zweig A: Regression (spotlight_position) ---
#         if is_regression:

#             Y_pred_1 = predict_regression(X_train_1, )
#             r2_test, r2_train = [], []
#             for (train_index, test_index) in kfold_indices:
#                 predictor_1 = make_pipeline(StandardScaler(), Ridge(solver="lsqr", max_iter=250000))
#                 predictor_2 = make_pipeline(StandardScaler(), Ridge(solver="lsqr", max_iter=250000))
#                 predictor_1.fit(z_train_1[train_index], y_train_1[pheno].to_numpy()[train_index])
#                 predictor_2.fit(z_train_2[train_index], y_train_2[pheno].to_numpy()[train_index])

#                 z_pred_train = (predictor_1.predict(z_train_1[train_index]) + predictor_2.predict(z_train_2[train_index])) / 2
#                 z_pred = (predictor_1.predict(z_train_1[test_index]) + predictor_2.predict(z_train_2[test_index])) / 2

#                 r2_test.append(r2_score(y_train_1[pheno].to_numpy()[test_index], z_pred))
#                 r2_train.append(r2_score(y_train_1[pheno].to_numpy()[train_index], z_pred_train))
#             phenotypes_scores[pheno] = [r2_train, r2_test]

#         # --- Zweig B: Binäre Klassifikation ---
#         elif n_classes == 2:
#             auc_test, auc_train = [], []
#             for (train_index, test_index) in kfold_indices:
#                 predictor_1 = make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss"))
#                 predictor_2 = make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss"))
#                 predictor_1.fit(z_train_1[train_index], y_train_1[pheno].to_numpy()[train_index])
#                 predictor_2.fit(z_train_2[train_index], y_train_2[pheno].to_numpy()[train_index])

#                 # Wahrscheinlichkeiten der positiven Klasse mitteln für sauberen ROC-AUC
#                 z_pred_train = (predictor_1.predict_proba(z_train_1[train_index])[:, 1] + predictor_2.predict_proba(z_train_2[train_index])[:, 1]) / 2
#                 z_pred = (predictor_1.predict_proba(z_train_1[test_index])[:, 1] + predictor_2.predict_proba(z_train_2[test_index])[:, 1]) / 2

#                 auc_test.append(roc_auc_score(y_train_1[pheno].to_numpy()[test_index], z_pred))
#                 auc_train.append(roc_auc_score(y_train_1[pheno].to_numpy()[train_index], z_pred_train))
#             phenotypes_scores[pheno] = [auc_train, auc_test]

#         # --- Zweig C: Multiclass Late Fusion (log_loss -> Softmax-Wahrscheinlichkeiten mitteln) ---
#         else:
#             acc_test, acc_train = [], []
#             for (train_index, test_index) in kfold_indices:
#                 predictor_1 = make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss"))
#                 predictor_2 = make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss"))
#                 predictor_1.fit(z_train_1[train_index], y_train_1[pheno].to_numpy()[train_index])
#                 predictor_2.fit(z_train_2[train_index], y_train_2[pheno].to_numpy()[train_index])

#                 probs_train = (predictor_1.predict_proba(z_train_1[train_index]) + predictor_2.predict_proba(z_train_2[train_index])) / 2
#                 probs_test = (predictor_1.predict_proba(z_train_1[test_index]) + predictor_2.predict_proba(z_train_2[test_index])) / 2

#                 classes = predictor_1.classes_
#                 y_pred_train = classes[np.argmax(probs_train, axis=1)]
#                 y_pred_test = classes[np.argmax(probs_test, axis=1)]

#                 acc_test.append(accuracy_score(y_train_1[pheno].to_numpy()[test_index], y_pred_test))
#                 acc_train.append(accuracy_score(y_train_1[pheno].to_numpy()[train_index], y_pred_train))
#             phenotypes_scores[pheno] = [acc_train, acc_test]

#     return phenotypes_scores

