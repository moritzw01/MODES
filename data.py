"""Multimodal3DIDent as a PyTorch dataset from the official repository."""

import io
import json
import os
import numpy as np
import pandas as pd
import torch
from collections import Counter, OrderedDict
from nltk.tokenize import sent_tokenize, word_tokenize
from torchvision.datasets.folder import pil_loader
from torchvision import transforms
from torch.utils.data import Dataset 
import keras
import keras_hub
from pathlib import Path

from utils import to_torch_cpu

from typing import Union, Annotated

from pydantic import TypeAdapter, Field, SkipValidation


class OrderedCounter(Counter, OrderedDict):
    """Counter that remembers the order of elements encountered."""

    def __repr__(self):
        return "%s(%r)" % (self.__class__.__name__, OrderedDict(self))

    def __reduce__(self):
        return self.__class__, (OrderedDict(self),)


class Multimodal3DIdent(Dataset):
    """Multimodal3DIdent Dataset.

    Attributes:
        FACTORS (dict): names of factors for image and text modalities.
        DISCRETE_FACTORS (dict): names of discrete factors, respectively.
    """

    FACTORS = {
        "image": {
            0: "object_shape",
            1: "object_ypos",
            2: "object_xpos",
            3: "object_zpos",
            4: "object_alpharot",
            5: "object_betarot",
            6: "object_gammarot",
            7: "spotlight_pos",
            8: "object_color",
            9: "spotlight_color",
            10: "background_color"
        },
        "text": {
            0: "object_shape",
            1: "object_ypos",
            2: "object_xpos",
            3: "object_zpos",
            4: "object_color_index",
            5: "text_phrasing"
        }
    }

    DISCRETE_FACTORS = {
        "image": {
            0: "object_shape",
            1: "object_ypos",
            2: "object_xpos",
            3: "object_zpos",
        },
        "text": {
            0: "object_shape",
            1: "object_ypos",
            2: "object_xpos",
            3: "object_zpos",
            4: "object_color_index",
            5: "text_phrasing"
        }
    }



    def __init__(self, data_dir, modality_names, mode=None, transform=None,
                 has_labels=True, vocab_filepath=None, llm_type = "mini_lm"):
        """
        Args:
            data_dir (string): path to  directory.
            mode (string): name of data split, 'train', 'val', or 'test'.
            transform (callable): Optional transform to be applied.
            has_labels (bool): Indicates if the data has ground-truth labels.
            vocab_filepath (str): Optional path to a saved vocabulary. If None,
              the vocabulary will be (re-)created.
        """

        self.skip_raw_data = False

        self.mod_names = modality_names
        self.mode = mode
        self.transform = transform
        self.has_labels = has_labels
        self.data_dir = data_dir
        if mode:
            self.data_dir_mode = os.path.join(data_dir, mode)
        else:
            self.data_dir_mode = data_dir
        self.latents_text_filepath = \
            os.path.join(self.data_dir_mode, "latents_text.csv")
        self.latents_image_filepath = \
            os.path.join(self.data_dir_mode, "latents_image.csv")
        self.text_filepath = \
            os.path.join(self.data_dir_mode, "text", "text_raw.txt")
        self.image_dir = os.path.join(self.data_dir_mode, "images")

        # load text

        self.llm_type = llm_type
        
        if self.llm_type == "mini_lm": 
            self.preprocessor = keras_hub.models.BertPreprocessor.from_preset(
                "all_minilm_l6_v2_en", 
                sequence_length=64     
            )

            self.id2tokens = self._tokenize_bert()
            self.num_samples = len(self.id2tokens)
        else: 
            text_in_sentences, text_in_words = self._load_text()
            self.text_in_sentences = text_in_sentences   # sentence-tokenized text
            self.text_in_words = text_in_words           # word-tokenized text

            # determine num_samples and max_sequence_length
            self.num_samples = len(self.text_in_sentences)
            self.max_sequence_length = \
                max([len(sent) for sent in self.text_in_words]) + 1  # +1 for "eos"

            # load or create the vocabulary (i.e., word <-> index maps)
            self.w2i, self.i2w = self._load_vocab(vocab_filepath)
            self.vocab_size = len(self.w2i)
            if vocab_filepath:
                self.vocab_filepath = vocab_filepath
            else:
                self.vocab_filepath = os.path.join(self.data_dir, "vocab.json")

        # optionally, load ground-truth labels
        if has_labels:
            self.labels = self._load_labels()

        # create list of image filepaths
        image_paths = []
        width = int(np.ceil(np.log10(self.num_samples)))
        for i in range(self.num_samples):
            fp = os.path.join(self.image_dir, str(i).zfill(width) + ".png")
            image_paths.append(fp)
        self.image_paths = image_paths

        # transforms for dinoV2 
        self.transform = transforms.Compose([
                    transforms.Resize((518, 518)),
                    transforms.ToTensor(),
                    transforms.Lambda(lambda x: x.permute(1, 2, 0))
                ])




    def _tokenize_bert(self): 
        id2tokens = {}
        with open(self.text_filepath, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()

        id2tokens = {}
        chunk_size = 10000

        for start in range(0, len(lines), chunk_size):
            chunk = lines[start : start + chunk_size]
            encoded = self.preprocessor(chunk)

            tok = to_torch_cpu(encoded["token_ids"])
            seg = to_torch_cpu(encoded["segment_ids"])
            mask = to_torch_cpu(encoded["padding_mask"])

            for offset in range(len(chunk)):
                id2tokens[start + offset] = {
                    "token_ids": tok[offset],
                    "segment_ids": seg[offset],
                    "padding_mask": mask[offset],
                }

        return id2tokens

    
    def get_w2i(self, word):
        try:
            return self.w2i[word]
        except KeyError:
            return "{unk}"  # special token for unknown words

    def _load_text(self):
        print(f"Tokenization...")

        # load raw text
        with open(self.text_filepath, "r") as f:
            text_raw = f.read()

        # create sentence-tokenized text
        text_in_sentences = sent_tokenize(text_raw)

        # create word-tokenized text
        text_in_words = [word_tokenize(sent) for sent in text_in_sentences]

        return text_in_sentences, text_in_words

    def _load_labels(self):

        # load image labels
        z_image = pd.read_csv(self.latents_image_filepath)

        # load text labels
        z_text = pd.read_csv(self.latents_text_filepath)

        # check if all factors are present
        for v in self.FACTORS["image"].values():
            assert v in z_image.keys()
        for v in self.FACTORS["text"].values():
            assert v in z_text.keys()

        # create label dict
        labels = {"z_image": z_image, "z_text": z_text}

        return labels

    def _create_vocab(self, vocab_filepath):
        print(f"Creating vocabulary as '{vocab_filepath}'...")

        # initialize counter and word <-> index maps
        ordered_counter = OrderedCounter()  # counts occurrence of each word
        w2i = dict()  # word-to-index map
        i2w = dict()  # index-to-word map
        unique_words = []

        # add special tokens for padding, end-of-string, and unknown words
        special_tokens = ["{pad}", "{eos}", "{unk}"]
        for st in special_tokens:
            i2w[len(w2i)] = st
            w2i[st] = len(w2i)

        for i, words in enumerate(self.text_in_words):
            ordered_counter.update(words)

        for w, _ in ordered_counter.items():
            if w not in special_tokens:
                i2w[len(w2i)] = w
                w2i[w] = len(w2i)
            else:
                unique_words.append(w)
        if len(w2i) != len(i2w):
            print(unique_words)
            raise ValueError("Mismatch between w2i and i2w mapping")

        # save vocabulary to disk
        vocab = dict(w2i=w2i, i2w=i2w)
        with io.open(vocab_filepath, "wb") as vocab_file:
            jd = json.dumps(vocab, ensure_ascii=False)
            vocab_file.write(jd.encode("utf8", "replace"))

        return vocab

    def _load_vocab(self, vocab_filepath=None):
        if vocab_filepath is not None:
            with open(vocab_filepath, "r") as vocab_file:
                vocab = json.load(vocab_file)
        else:
            new_filepath = os.path.join(self.data_dir, "vocab.json")
            vocab = self._create_vocab(vocab_filepath=new_filepath)
        return (vocab["w2i"], vocab["i2w"])

    def __getitem__(self, idx):
        # load image
        if self.skip_raw_data: 
            return MultiModalSample(
                idx=idx,
                modalities= None
            )

        img_name = self.image_paths[idx]
        image = pil_loader(img_name)
        if self.transform is not None:
            image = self.transform(image)


        image_mod = ModalityData(
        data=image,
        name="image",
        metadata={"image_name": img_name}
    )
        # Load text
        if self.llm_type == "mini_lm": 
            data = self.id2tokens[idx]
            # dummy for now 
            words = []
        else: 

            words = self.text_in_words[idx]

            words = words + ["{eos}"]
            words = words[:self.max_sequence_length]

            words = words + [
                "{pad}" for _ in range(
                    self.max_sequence_length - len(words)
                )
            ]

            token_ids = torch.tensor(
                [self.get_w2i(w) for w in words],
                dtype=torch.long
            )


            # BERT inputs
            padding_mask = (token_ids != self.get_w2i("{pad}")).long()

            segment_ids = torch.zeros_like(token_ids)

            data={"token_ids": token_ids,
                  "segment_ids": segment_ids,
                  "padding_mask": padding_mask
                  },

        text_mod = ModalityData(
            data=data,
            name="text",
            metadata={"words": words}
        )

        # Load labels
        if self.has_labels:
            image_mod.z = {
                k: v[idx]
                for k, v in self.labels["z_image"].items()
            }

            text_mod.z = {
                k: v[idx]
                for k, v in self.labels["z_text"].items()
            }

        sample = MultiModalSample(
        idx=idx,
        modalities={
            "image": image_mod,
            "text": text_mod
        }
    )

        return sample

    def __len__(self):
        return self.num_samples


from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any
import torch
import numpy as np

class ModalityType(Enum):
    IMAGE = "image"
    TEXT = "text"


@dataclass
class ImageModality:
    data: torch.Tensor # image data 
    image_name: str
    z_image: dict | None = None
    @property
    def shape(self):
        return self.data.shape

@dataclass
class TextModality:
    indices: torch.Tensor
    data: torch.Tensor # one-hot coding 
    words: list[str]
    z_text: dict | None = None
    
    @property
    def shape(self):
        return self.data.shape


@dataclass
class ModalityData:
    data: torch.Tensor | dict[str, torch.Tensor]
    name: str
    metadata: dict | None = None
    z: dict | None = None

    @property
    def shape(self):
        if isinstance(self.data, dict):
            return {
                key: value.shape
                for key, value in self.data.items()
            }
        return self.data.shape


@dataclass
class MultiModalSample:
    idx: int
    modalities: dict[str, ModalityData] | None 

    @property
    def mod_names(self):
        return list(self.modalities.keys())


@dataclass
class Modality:
    name: ModalityType  # Kann als Enum oder String übergeben werden
    encoder: keras.Model
    decoder: keras.Model
    zm_size: int
    input_shape: dict | tuple 
    representation_fn: callable = None

    def __post_init__(self):
        if not isinstance(self.name, ModalityType):
            try:
                self.name = ModalityType(self.name)
            except ValueError:
                valid_names = [e.value for e in ModalityType]
                raise ValueError(
                    f"name: '{self.name}'. "
                    f"valid names: {valid_names}"
                )


from pydantic import PlainSerializer, BaseModel, ConfigDict

class DeMuReFusionConfig(BaseModel):
    model_config = ConfigDict(
        arbitrary_types_allowed=True
    )
    mask: bool
    beta: float 
    gamma: float 
    ckpt_path: Path
    modalities: Dict[ModalityType, Modality] = Field(
        default_factory=dict,
        exclude=True
    )

    #modalities: Dict[ModalityType, Modality] = field(default_factory=dict, init=False, repr=False)
    shared_size: int = 128
    specific_size: int = 64
    
    @property
    def modality_names(self) -> list[str]:
        return list(self.modalities.keys())
    
    @property
    def encoders(self) -> dict[str, torch.nn.Module]:
        return {name: mod.encoder for name, mod in self.modalities.items()}
    
    @property
    def decoders(self) -> dict[str, torch.nn.Module]:
        return {name: mod.decoder for name, mod in self.modalities.items()}
    
    @property
    def z_sizes(self) -> dict[str, int]:
        return {name: mod.zm_size for name, mod in self.modalities.items()}
    
    @property
    def modality_shapes(self) -> dict[str, tuple]:
        return {name: mod.input_shape for name, mod in self.modalities.items()}

    @property
    def representation_fns(self):
        return {
            name: modality.representation_fn
            for name, modality in self.modalities.items()
        }

class WarmUpType(Enum): 
    LINEAR_BURN = "linear_burn"


class DeMuReMIFusionConfig(DeMuReFusionConfig): 
    
    warmup_type: WarmUpType

    mi_lr: float = 1e-4
    mi_num_iter:int = 5
    l1: float | None  = 0.1
    l2: float | None = 0.1
    
    burn_duration: float | None = None
    plateau_duration: float | None = None
    
class TrainConfig(BaseModel):

    batch_size: int
    warmup_batch_size: int 
    experiment_path: Path
    
    epochs_enc: int = 10
    epochs_dec: int = 10

    lr_enc: float = 1e-3
    lr_dec: float = 1e-3

    iteration_count: int = 5
    extra_encoder_training: int = 3
    no_mask_epochs: int = 2
    temp_annealing_type: str = "exponential"


class ExperimentConfig(BaseModel):
    fusion: DeMuReFusionConfig | DeMuReMIFusionConfig
    train: TrainConfig


from pydantic import ConfigDict


def load_configs(config_path: Path, modalities: dict):

    fusion_adapter = TypeAdapter(ExperimentConfig)

    raw_json = Path(config_path).read_text(encoding="utf-8")
    loaded_config = fusion_adapter.validate_json(raw_json)

    loaded_config.fusion.modalities = modalities

    return loaded_config.fusion, loaded_config.train

def load_train_config(config_path: Path): 
    fusion_adapter = TypeAdapter(ExperimentConfig)
    raw_json = Path(config_path).read_text(encoding="utf-8")
    loaded_config = fusion_adapter.validate_json(raw_json)
    return loaded_config.train


def save_configs(train_config: TrainConfig, fusion_config: DeMuReFusionConfig, save_dir:Path): 
    exp_config = ExperimentConfig(fusion=fusion_config, train=train_config)
    exp_adapter = TypeAdapter(
        ExperimentConfig
    )
    save_path = save_dir / "experiment_config.json"
    save_path.write_bytes(exp_adapter.dump_json(exp_config, indent=4))



def collate_multimodal_fn(batch: list[MultiModalSample]):

    collated_data = {}
    
    collated_data["id"] = torch.tensor(
        [item.idx for item in batch],
        dtype=torch.long
    )

    if batch[0].modalities is None: 
        return collated_data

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
