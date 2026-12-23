# Information-Theoretic Disentanglement in Multimodal Representation Learning

**Extending MODES with mutual information and textual modalities**  
YZM5110 Practical Project — Moritz Wendekamm

## Overview

This project adapts [MODES](https://github.com/uhlerlab/MODES) (Multi-mOdal Disentangled Embedding Space) to paired images and text. It investigates whether explicit mutual information (MI) regularization can improve the separation of shared and modality-specific information in a reconstruction-based multimodal representation learning framework.

The implementation uses frozen DINOv2 and BERT backbones, trainable projection heads, embedding-space decoders, alternating latent optimization, and optional adaptive masking. The MI extension adds a CLUB estimator to discourage statistical dependence between the shared and specific representations of a modality, and an InfoNCE critic to encourage shared information across modalities.

The intended application is the analysis of multimodal representations, including the study of redundant and complementary information. The experiments use a controlled synthetic benchmark rather than a deployed end-user application.

**Results in brief:** The experiments did not demonstrate convincing disentanglement of the evaluated ground-truth factors. MI regularization alone yielded results similar to the unregularized baseline. In conjunction with masking, the observed improvement in separation of image-specific factors was marginal.

## Repository snapshot and reproducibility status

The public main-branch commit inspected for this documentation was [329ce5e](https://github.com/moritzw01/MODES/commit/329ce5e488ca7abc77a260cc002c2b2fc5ce0df4).

The training and evaluation entry points, dependency specification, lockfile and analysis notebook are available in this snapshot. The original experiment JSON files, saved result CSVs and checkpoints were not present in the inspected repository tree. They are required for exact reproduction of the reported experiments and should be archived when available. The original SLURM environment and full training history were not recoverable during the temporary cluster downtime. The commands and example configurations below explain how the code is intended to be used; they are not a claim that the submitted snapshot has been rerun end to end.

## Repository structure

| File | Purpose |
| --- | --- |
| `main.py` | Training entry point: builds the modalities, loads configurations, prepares data and caches, trains the fusion model and saves representations. |
| `data.py` | Multimodal3DIdent dataset, text preprocessing, sample collation and Pydantic configuration classes. |
| `models.py` | Embedding decoders, representation extraction functions, and `FastCachedEncoder`. Also contains alternative raw-image and token decoders that are not selected by the training entry point. |
| `fusion.py` | Reconstruction-based MODES implementation, MI extension, three-stage optimization, learnable masks, MI scheduling, cache management and checkpoints. |
| `mi_estimators.py` | CLUB and InfoNCE estimator implementations. |
| `test.py` | Checkpoint-based latent extraction and parallel linear probing, writing the results to a CSV file. |
| `evaluation.py` | Extraction of latent representations and ground-truth labels, linear classifiers/regressors and evaluation metrics. |
| `utils.py` | Backbone loading, data conversion, experiment directories and loss plotting. |
| `analyze.ipynb` | Exploratory analysis of ground-truth dependencies, saved training histories and linear-probe results. |
| `testing_bert.ipynb` | Auxiliary BERT experimentation notebook. |
| `train.sh` | Existing SLURM launcher (legacy arguments; see the updated launch instructions below). |
| `pyproject.toml`, `uv.lock`, `.python-version` | Project dependencies, dependency lockfile and Python version. |

## Installation

Clone the repository and check out the relevant source revision:

```bash
git clone https://github.com/moritzw01/MODES.git
cd MODES
git checkout 329ce5e488ca7abc77a260cc002c2b2fc5ce0df4
```

Python 3.11 is specified in `.python-version`. Install [uv](https://docs.astral.sh/uv/) and create the environment from the committed dependency specification and lockfile:

```bash
uv sync --locked
```

The declared dependencies include TensorFlow 2.19.0, tf-keras 2.19.0, PyTorch 2.4.1, TorchVision 0.19.1, TorchAudio 2.4.1, Keras, KerasHub, NumPy, pandas, scikit-learn, Pydantic, Matplotlib and fvcore. The lockfile records the resolved versions. TensorFlow is the training backend; PyTorch provides the dataset and data-loading utilities.

**Platform note:** The project currently declares `tensorflow-metal`, an Apple-specific dependency. On Linux/NVIDIA systems, the dependency must be made platform-conditional or omitted in a separate environment; install the appropriate TensorFlow/GPU runtime for the cluster. The original environment should be retained separately where possible. Do not assume that the macOS lockfile reproduces the original Linux cluster environment without changes.

Verify the basic installation and GPU visibility:

```bash
uv run python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
uv run python main.py --help
uv run python test.py --help
```

KerasHub downloads pretrained model presets and tokenizer assets on first use. The code selects `dinov2_base`, `bert_small_en_uncased`, and the `all_minilm_l6_v2_en` BERT preprocessor preset (sequence length 64). Exact preset versions and downloaded weights should be archived for long-term reproducibility.

## Dataset

The experiments use [Multimodal3DIdent](https://zenodo.org/records/7678231), introduced by Daunhawer et al. at ICLR 2023. The official dataset generation code is available at [imantdaunhawer/Multimodal3DIdent](https://github.com/imantdaunhawer/Multimodal3DIdent).

Download and extract the official dataset locally. The loader expects the following directory structure:

```text
m3di/
├── train/
│   ├── images/
│   ├── text/text_raw.txt
│   ├── latents_image.csv
│   └── latents_text.csv
├── val/
│   ├── images/
│   ├── text/text_raw.txt
│   ├── latents_image.csv
│   └── latents_text.csv
└── test/
    ├── images/
    ├── text/text_raw.txt
    ├── latents_image.csv
    └── latents_text.csv
```

| Split | Paired observations |
| --- | ---: |
| Training | 125,000 |
| Validation | 10,000 |
| Test | 10,000 |

Images are resized to 518 × 518 and represented as channels-last tensors. The textual descriptions are converted into token IDs, segment IDs and padding masks. Paired samples and ground-truth factors are identified by the dataset index. Training and validation loaders use `shuffle=False` because the directly optimized latent arrays are indexed in dataset order.

Shared factors include object shape and horizontal/vertical position. Text phrasing is text-specific, while rotation and lighting factors are image-specific. Object color is partially shared and correlated with position. The constant z-position is not informative for disentanglement evaluation.

## Learning architecture

The frozen visual backbone provides the DINOv2 CLS representation, and the frozen language backbone provides the pooled BERT representation. Modality-specific trainable heads map each into two latent spaces:

- shared representation, intended to capture common information;
- specific representation, intended to preserve information unique to a modality.

The decoders reconstruct pretrained embedding vectors instead of raw images or text. This reduces decoder complexity but changes the reconstruction problem relative to the original MODES setup and is an important limitation.

### Alternating training phases

1. **Modality-specific latent optimization:** Optimize modality-specific latent variables and the relevant trainable components through cross-modal reconstruction while holding the complementary shared latent representation fixed.
2. **Shared latent optimization:** Optimize the shared latent target while holding the learned specific latent variables fixed.
3. **Encoder-head optimization:** Train the projection heads to predict the optimized latent targets from frozen backbone representations.

When enabled, adaptive masks learn dimension assignments and encourage sparsity. Their temperature is annealed during training. In the MI variant, CLUB discourages dependence between private and shared latents, and InfoNCE encourages dependence between the shared outputs of different modalities. The MI coefficients are scheduled using a burn-in, ramp-up and plateau.

Training requires paired modalities. An individual modality can provide its own representations during inference, but missing- or corrupted-input robustness was not separately established.

### Cached training

`FastCachedEncoder` maintains separate train and validation caches. It computes each backbone embedding once, indexed by sample ID, and can persist the cache to disk. Once all samples are cached, the dataset switches to `skip_raw_data=True` and the collate function returns only IDs. Subsequent iterations can use larger batches without loading the original image and text tensors or recomputing the backbone embeddings.

The reported preliminary observation was approximately 100 times more training steps in an eight-hour period after caching and data-loader optimization. This is an observed approximate throughput comparison, not a controlled hardware benchmark.

## Experiment configurations

`main.py` accepts a JSON file with two top-level objects, `fusion` and `train`. `data.py` defines their schemas in `ExperimentConfig`, `DeMuReFusionConfig`, `DeMuReMIFusionConfig` and `TrainConfig`. The MI configuration adds fields including `warmup_type`, `mi_lr`, `mi_num_iter`, `l1`, `l2`, `burn_duration`, and `plateau_duration`.

The four reported ablations are:

| Configuration | Masking | MI regularization | Evaluated checkpoint iteration |
| --- | --- | --- | ---: |
| Baseline | No | No | 60 |
| Mask | Yes | No | 60 |
| MI | No | Yes | 90 |
| Mask + MI | Yes | Yes | 60 |

The report specifies a shared dimension of 400, batch size 4096, cache warm-up batch size 64, 100 outer iterations, learning rates of 0.001, five epochs per optimization phase, and five additional encoder epochs. For MI experiments, the reported regularization coefficients are 0.1 and 0.1, MI learning rate 0.001, five critic optimization steps, a 10% burn-in, 50% ramp-up and 40% plateau. The selected checkpoints were not all taken at the same iteration.

The original JSONs are the authoritative source for the precise run settings. The following is an **illustrative configuration in the expected schema**, not a recovered historical experiment file. In particular, the example private size of 600 matches the hard-coded extraction size in the current `test.py`; verify it against the original configurations.

```json
{
  "fusion": {
    "mask": true,
    "beta": 0.0001,
    "gamma": 0.0001,
    "ckpt_path": "runs/example/checkpoints",
    "shared_size": 400,
    "specific_size": 600,
    "warmup_type": "linear_burn",
    "mi_lr": 0.001,
    "mi_num_iter": 5,
    "l1": 0.1,
    "l2": 0.1,
    "burn_duration": 0.1,
    "plateau_duration": 0.4
  },
  "train": {
    "batch_size": 4096,
    "warmup_batch_size": 64,
    "experiment_path": "runs/example",
    "epochs_enc": 5,
    "epochs_dec": 5,
    "lr_enc": 0.001,
    "lr_dec": 0.001,
    "iteration_count": 100,
    "extra_encoder_training": 5,
    "no_mask_epochs": 1,
    "temp_annealing_type": "linear"
  }
}
```

For non-MI configurations, omit the MI-specific fields from the `fusion` object. Set `mask` to the desired ablation setting, and use separate experiment directories to prevent overwriting artifacts. Save the original four configurations in the repository when they become available.

**Important:** The current MI implementation has known differences and integration issues compared to the report (see Reproducibility limitations below). The example configuration documents the input format, not a verified executable reproduction of the reported run.

## Training

The current argument interface is:

```bash
uv run python -u main.py \
    --data_dir /path/to/m3di \
    --config_path /path/to/experiment_config.json
```

If a compatible, complete set of pretrained embedding caches is available, pass the directory that contains the cache files:

```bash
uv run python -u main.py \
    --data_dir /path/to/m3di \
    --config_path /path/to/experiment_config.json \
    --cache_path /path/to/caches
```

The expected cache files are `cache_image.pkl`, `cache_text.pkl`, `val_cache_image.pkl`, and `val_cache_text.pkl` for the corresponding modalities and splits. They must match the dataset, ordering, encoder presets and embedding dimensions. Without `--cache_path`, the training entry point creates caches under the experiment checkpoint directory.

### SLURM

The committed `train.sh` uses a legacy command-line interface. The following job file is a reconstructed, portable launcher for the **current** `main.py` interface, not the original server script. Resource values are illustrative and must be adjusted to the available cluster. Save it as `train_current.sbatch` if needed.

```bash
#!/usr/bin/env bash
#SBATCH --job-name=modes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export KERAS_BACKEND=tensorflow

DATA_DIR="${1:?Provide dataset directory}"
CONFIG_PATH="${2:?Provide configuration path}"
CACHE_PATH="${3:-}"
ARGS=(--data_dir "$DATA_DIR" --config_path "$CONFIG_PATH")
if [ -n "$CACHE_PATH" ]; then
    ARGS+=(--cache_path "$CACHE_PATH")
fi

uv run python -u main.py "${ARGS[@]}"
```

Submit from the repository root:

```bash
sbatch train_current.sbatch /path/to/m3di /path/to/config.json
# Optional third argument: /path/to/caches
```

The configured Python environment must be compatible with the cluster GPU. Partition, account and module-loading instructions depend on the cluster.

## Evaluation

`test.py` supports three stages: `extract`, `probe`, and `all`. It requires `--iter_round` and uses the experiment directory from the JSON configuration to locate the saved checkpoints.

Extract the representations from a selected checkpoint and run linear probes:

```bash
uv run python -u test.py \
    --data_dir /path/to/m3di \
    --config_path /path/to/experiment_config.json \
    --cache_path /path/to/compatible/caches \
    --iter_round 60 \
    --stage all
```

Use iteration 90 for the MI-only configuration in the reported comparison. To rerun only the probes after the representation pickle has been generated, use:

```bash
uv run python -u test.py \
    --data_dir /path/to/m3di \
    --config_path /path/to/experiment_config.json \
    --iter_round 60 \
    --stage probe
```

For each modality, linear probes evaluate the shared representation, the specific representation, and their concatenation (`both` refers to the two subspaces of the same modality, not fusion of image and text). Ridge regression is evaluated using R²; Ridge classifiers are evaluated using accuracy. The probes fit on training representations and are evaluated on the test partition. The masked representations are used when `fusion.mask` is true.

The reported constant z-position score is uninformative. The separation gap (specific minus shared average R² for the six image-specific factors) is a descriptive measure, not a proof of disentanglement.

### Output files

The experiment directory is created by `utils.make_exp_path()`.

| Artifact | Description |
| --- | --- |
| `checkpoints/train_tracker.npz` | Per-phase training/validation losses, recorded masks, and (in the MI variant) estimator learning losses. |
| `checkpoints/fusion_checkpoint_iter<N>` | TensorFlow checkpoint prefix, written at configured loop intervals (every ten outer iteration indices in the current implementation). |
| `checkpoints/results_iter_<N>.pkl` | Extracted train/validation/test representations for the selected checkpoint. |
| `checkpoints/probe_results_iter_<N>.csv` | Per-factor, per-modality and per-subspace train/test scores. |
| `plots/train_curves.pdf` | Reconstruction/encoder training curves produced by `utils.plot_losses()` when the training entry point reaches its plotting stage. |
| `checkpoints/*_output_reps.pkl` | Exported representations from the final inference stage, when successfully completed. |

The analysis notebook `analyze.ipynb` contains code for reading `train_tracker.npz` and probe CSVs, analyzing masks and ground-truth dependencies, and plotting loss curves and factor-level scores. Adapt its hard-coded paths to the local experiment directories. Some publication figures and tables were assembled separately from the saved CSVs.

## Small runnable example

The following smoke test exercises both MI estimator interfaces with small synthetic tensors. It is intended to verify imports and scalar loss computation without downloading the dataset or pretrained models. It is not evidence that the complete training pipeline reproduces the reported experiments.


Negative learning losses can occur: CLUB uses a scaled conditional Gaussian negative log-likelihood, and InfoNCE returns the negative of its estimated lower bound. Neither learning loss is itself the true mutual information.

## Reported results

The mean test R² over the six image-specific factors was:

| Configuration | Shared | Specific | Specific − Shared |
| --- | ---: | ---: | ---: |
| Baseline | 0.491 | 0.573 | 0.082 |
| Mask | 0.242 | 0.348 | 0.106 |
| MI | 0.499 | 0.569 | 0.070 |
| Mask + MI | 0.257 | 0.376 | 0.119 |

These are descriptive results from the reported experiment outputs, rounded from the original probe CSVs. Masking reduced factor predictability in both latent subspaces; the MI objective did not provide a convincing overall improvement in disentanglement. Each configuration was evaluated with only one training run, so robustness across random initializations was not established.

## Reproducibility limitations and known snapshot issues

- The original four JSON configurations, saved probe CSVs, checkpoints, complete cluster logs and exact historical seed need to be archived. The inspected training entry point does not explicitly set an overall training seed. A seed in the small smoke test above is an example.
- The published `mi_estimators.py` currently materializes pairwise tensors in CLUB and InfoNCE. The report describes a linear-complexity CLUB calculation and InfoNCE subsampling; those optimizations are not visible in the inspected estimator and critic-training code. Full-batch pairwise estimators can require substantial GPU memory.
- `evaluation.py` computes classification accuracy. Verify the metric labels if evaluating binary factors.
- Cached representations depend on the pretrained model version, preprocessing, split ordering and tensor shapes. KerasHub presets are external dependencies; exact model revisions and downloaded assets have not been pinned in this snapshot. GPU and dependency differences may affect reproduction.

## References and acknowledgements

- Tonekaboni et al., [A Representation Fusion Framework for Decoupling Diagnostic Information in Multimodal Learning](https://doi.org/10.1038/s41746-025-02144-6), npj Digital Medicine, 2025. Original [MODES implementation](https://github.com/uhlerlab/MODES).
- Daunhawer et al., [Identifiability Results for Multimodal Contrastive Learning](https://arxiv.org/abs/2303.09166), ICLR 2023. Multimodal3DIdent benchmark.
- Cheng et al., [CLUB: A Contrastive Log-ratio Upper Bound of Mutual Information](https://arxiv.org/abs/2006.12013), ICML 2020.
- van den Oord et al., [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748), 2018. InfoNCE.
- Oquab et al., [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193), 2023.
- Devlin et al., [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805), 2018.

The project builds on the original MODES framework and the cited estimator implementations. The report declares LLM assistance in translating/adapting parts of the MI estimator code.
