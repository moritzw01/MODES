
import keras
import tensorflow as tf

class DINOv2Decoder(keras.Model):

    def __init__(
        self,
        latent_dim=256,
        image_size=224,
        channels=3,
        **kwargs
    ):
        super().__init__(**kwargs)

        assert image_size == 224, "Currently supports 224x224"

        self.decoder = keras.Sequential([

            # Project latent vector into spatial representation
            keras.layers.Dense(7 * 7 * 256, activation="gelu"),
            keras.layers.Reshape((7, 7, 256)),

            # 7 -> 14
            keras.layers.Conv2DTranspose(
                256, 4, strides=2, padding="same",
                activation="gelu"
            ),

            # 14 -> 28
            keras.layers.Conv2DTranspose(
                128, 4, strides=2, padding="same",
                activation="gelu"
            ),

            # 28 -> 56
            keras.layers.Conv2DTranspose(
                64, 4, strides=2, padding="same",
                activation="gelu"
            ),

            # 56 -> 112
            keras.layers.Conv2DTranspose(
                32, 4, strides=2, padding="same",
                activation="gelu"
            ),

            # 112 -> 224
            keras.layers.Conv2DTranspose(
                channels, 4, strides=2, padding="same",
                activation="sigmoid"
            )

        ])

    def call(self, z, training=False):
        return self.decoder(z, training=training)


class DINOv2EmbeddingDecoder(keras.Model):
    def __init__(self, latent_dim=256, output_dim=768, **kwargs):
        super().__init__(**kwargs)

        self.decoder = keras.Sequential([
            keras.Input(shape=(latent_dim,)),
            keras.layers.Dense(512, activation="gelu"),
            keras.layers.LayerNormalization(),
            keras.layers.Dense(output_dim)
        ])

    def call(self, z, training=False):
        return self.decoder(z, training=training)


class BERTDecoder(keras.Model):

    def __init__(
        self,
        latent_dim=256,
        sequence_length=128,
        vocab_size=30522,
        hidden_dim=512,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.sequence_length = sequence_length
        self.vocab_size = vocab_size

        self.decoder = keras.Sequential([

            keras.layers.Dense(hidden_dim, activation="gelu"),
            keras.layers.LayerNormalization(),

            keras.layers.Dense(hidden_dim, activation="gelu"),

            # Reconstruct token distributions
            keras.layers.Dense(
                sequence_length * vocab_size
            ),

            keras.layers.Reshape(
                (sequence_length, vocab_size)
            )

        ])

    def call(self, z, training=False):
        return self.decoder(z, training=training)


class BERTEmbeddingDecoder(keras.Model):
    def __init__(self, latent_dim=256, output_dim=512, **kwargs):
        super().__init__(**kwargs)

        self.decoder = keras.Sequential([
            keras.Input(shape=(latent_dim,)),
            keras.layers.Dense(512, activation="gelu"),
            keras.layers.LayerNormalization(),
            keras.layers.Dense(output_dim)
        ])

    def call(self, z, training=False):
        return self.decoder(z, training=training)


class CachedEncoder(keras.Model):
    def __init__(self, backbone, heads, **kwargs):
        super().__init__(**kwargs)
        self.backbone = backbone
        self.heads = heads
        self.cache = {} 

    def clear_cache(self): 
        self.cache = {}

    def get_representation(self, inputs, idx=None):
        # run this before the taping --> no taping of the backbone 
        if idx is None:
            return self.backbone(inputs, training=False)

        if isinstance(idx, int):
            batch_size = int(tf.shape(tf.nest.flatten(inputs)[0])[0])
            idx_list = list(range(idx, idx + batch_size))
        else:
            idx_list = idx.numpy().tolist() if hasattr(idx, "numpy") else list(idx)

        reps = [None] * len(idx_list)
        missing_pos = []
        missing_ids = []

        for pos, sample_id in enumerate(idx_list):
            if sample_id in self.cache:
                reps[pos] = self.cache[sample_id]
            else:
                missing_pos.append(pos)
                missing_ids.append(sample_id)

        if missing_pos:
            print(
                f"Cache miss: {len(missing_pos)}/{len(idx_list)}",
                flush=True
            )
            # lambda is a way to extract the data from nested data structs like dicts etc
            missing_inputs = tf.nest.map_structure(lambda x: tf.gather(x, missing_pos), inputs)
            computed = self.backbone(missing_inputs, training=False)

            for pos, sample_id, rep in zip(missing_pos, missing_ids, computed):
                self.cache[sample_id] = rep
                reps[pos] = rep

        return tf.stack(reps, axis=0)

    def call(self, inputs, idx=None, representation=None, training=False):
        # calling with the representation outside of the taping 
        if representation is None:
            representation = self.get_representation(inputs, idx=idx)

        output1, output2 = self.heads(representation, training=training)
        return [output1, output2, representation]


from pathlib import Path
import pickle

import keras
from keras import ops

class FastCachedEncoder(keras.Model):

    def __init__(
        self, backbone, heads, num_samples=125000, emb_dim=768, **kwargs
    ):
        super().__init__(**kwargs)
        self.backbone = backbone
        self.heads = heads
        self.num_samples = num_samples
        self.emb_dim = emb_dim

        self.cache_tensor = self.add_weight(
            shape=(num_samples, emb_dim),
            initializer="zeros",
            dtype="float32",
            trainable=False,
            name="embedding_cache",
        )
        self.is_cached = self.add_weight(
            shape=(num_samples,),
            initializer="zeros",
            dtype="bool",
            trainable=False,
            name="cache_mask",
        )

    @property
    def is_fully_cached(self):
        return bool(ops.all(self.is_cached))

    def clear_cache(self):
        self.is_cached.assign(ops.zeros((self.num_samples,), dtype="bool"))

    def get_cached_representation(self, idx):
        """Reiner, ultraschneller VRAM-Lookup nur über IDs (ohne Backbone)."""
        idx = ops.cast(idx, "int32")
        return ops.take(self.cache_tensor, idx, axis=0)

    def get_representation(self, inputs, idx):
        """Berechnet fehlende Embeddings über den Backbone und speichert sie im Cache."""
        idx = ops.cast(idx, "int32")
        batch_cached_mask = ops.take(self.is_cached, idx, axis=0)
        missing_mask = ops.logical_not(batch_cached_mask)

        if ops.any(missing_mask):
            missing_pos = ops.nonzero(missing_mask)[0]
            missing_ids = ops.take(idx, missing_pos, axis=0)
            missing_inputs = keras.tree.map_structure(
                lambda x: ops.take(x, missing_pos, axis=0), inputs
            )

            computed = self.backbone(missing_inputs, training=False)

            indices_2d = ops.expand_dims(missing_ids, axis=-1)
            self.cache_tensor.assign(
                ops.scatter_update(self.cache_tensor, indices_2d, computed)
            )
            self.is_cached.assign(
                ops.scatter_update(
                    self.is_cached,
                    indices_2d,
                    ops.ones_like(missing_ids, dtype="bool"),
                )
            )

        return self.get_cached_representation(idx)

    def call(self, inputs=None, idx=None, representation=None, training=False):
        # give representation into call before taping to not tape the backbone
        if representation is None:
            if inputs is not None and idx is not None:
                # Mit Inputs + IDs -> Cache nutzen / befüllen
                representation = self.get_representation(inputs, idx=idx)
            elif idx is not None:
                # Nur mit IDs -> direkt aus dem Cache lesen
                representation = self.get_cached_representation(idx)
            elif inputs is not None:
                # Nur mit Inputs (z. B. beim Dummy-Init oder Test-Inference ohne Cache) -> direkt Backbone
                representation = self.backbone(inputs, training=False)
            else:
                raise ValueError(
                    "Entweder 'inputs', 'idx' oder 'representation' muss übergeben"
                    " werden."
                )
        output1, output2 = self.heads(representation, training=training)
        return [output1, output2, representation]

    def save_cache(self, filepath: Path):
        """Speichert den VRAM-Cache und die Maske als .pkl-Datei."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "cache_tensor": ops.convert_to_numpy(self.cache_tensor),
            "is_cached": ops.convert_to_numpy(self.is_cached),
            "num_samples": self.num_samples,
            "emb_dim": self.emb_dim,
        }

        with open(filepath, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


    def load_cache(self, filepath):
        """Lädt den Cache aus einer .pkl-Datei direkt in die VRAM-Variablen."""
        with open(filepath, "rb") as f:
            payload = pickle.load(f)

        if (
            payload["num_samples"] != self.num_samples
            or payload["emb_dim"] != self.emb_dim
        ):
            raise ValueError(
                f"Cache-Dimensionen passen nicht: Datei hat ({payload['num_samples']},"
                f" {payload['emb_dim']}), Modell erwartet ({self.num_samples},"
                f" {self.emb_dim})."
            )

        self.cache_tensor.assign(payload["cache_tensor"])
        self.is_cached.assign(payload["is_cached"])


class RepresentationAdapter(keras.layers.Layer):

    def call(self, inputs):
        raise NotImplementedError

class CLSAdapter(RepresentationAdapter):

    def call(self, inputs):
        return inputs[:, 0, :]


class MeanPoolingAdapter(RepresentationAdapter):

    def call(self, inputs):
        return tf.reduce_mean(inputs[:, 1:, :], axis=1)


class BertPooledAdapter(RepresentationAdapter):

    def call(self, inputs):
        return inputs["pooled_output"]


class BertMeanPoolingAdapter(RepresentationAdapter):

    def call(self, inputs):
        sequence = inputs["sequence_output"]
        mask = tf.cast(inputs["padding_mask"], sequence.dtype)
        mask = tf.expand_dims(mask, axis=-1)

        return tf.reduce_sum(sequence * mask, axis=1) / (
            tf.reduce_sum(mask, axis=1) + 1e-9
        )

# extracts the correct representation from the encoder 
def dino_cls(x):
    return x[:, 0, :]

def dino_mean(x):
    return tf.reduce_mean(x[:, 1:, :], axis=1)

def bert_cls(x):
    return x["sequence_output"][:, 0, :]

def bert_pooled(x):
    return x["pooled_output"]