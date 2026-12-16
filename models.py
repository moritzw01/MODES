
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


from pathlib import Path
import pickle

import keras
from keras import ops

class FastCachedEncoder(keras.Model):

    def __init__(
        self, backbone, heads, train_num_samples: int =125000, val_num_samples: int = None, emb_dim=768, **kwargs
    ):
        super().__init__(**kwargs)
        self.backbone = backbone
        self.heads = heads
        self.train_num_samples = train_num_samples
        self.emb_dim = emb_dim

        self.val_num_samples = val_num_samples

        self.cache_tensor = self.add_weight(
            shape=(train_num_samples, emb_dim),
            initializer="zeros",
            dtype="float32",
            trainable=False,
            name="embedding_cache",
        )
        self.is_cached = self.add_weight(
            shape=(train_num_samples,),
            initializer="zeros",
            dtype="bool",
            trainable=False,
            name="cache_mask",
        )

        self.val_cache_tensor = self.add_weight(
            name="val_cache_tensor",
            shape=(val_num_samples, emb_dim),
            initializer="zeros",
            trainable=False,
        )
        self.val_is_cached = self.add_weight(
            name="val_is_cached",
            shape=(val_num_samples,),
            dtype="bool",
            initializer="zeros",
            trainable=False,
        )
        self.lock = False # just compute the outputs but no caching 

    def _get_cache_vars(self, is_val=False):
        if is_val:
            return self.val_cache_tensor, self.val_is_cached, self.val_num_samples
        return self.cache_tensor, self.is_cached, self.train_num_samples

    def is_fully_cached(self, is_val=False):
        _, is_cached, _ = self._get_cache_vars(is_val)
        return bool(ops.all(is_cached))

    def clear_cache(self, is_val=False):
        _, is_cached, num_samples = self._get_cache_vars(is_val)
        is_cached.assign(ops.zeros((num_samples,), dtype="bool"))

    def get_cached_representation(self, idx, is_val=False):
        cache_tensor, _, _ = self._get_cache_vars(is_val)
        idx = ops.cast(idx, "int32")
        return ops.take(cache_tensor, idx, axis=0)

    def get_representation(self, inputs, idx, is_val=False):
        if self.lock: 
            return self.backbone(inputs, training = False)
        
        cache_tensor, is_cached, _ = self._get_cache_vars(is_val)
        idx = ops.cast(idx, "int32")
        batch_cached_mask = ops.take(is_cached, idx, axis=0)
        missing_mask = ops.logical_not(batch_cached_mask)

        
        
        if ops.any(missing_mask):
            missing_pos = ops.nonzero(missing_mask)[0]
            missing_ids = ops.take(idx, missing_pos, axis=0)
            missing_inputs = keras.tree.map_structure(
                lambda x: ops.take(x, missing_pos, axis=0), inputs
            )

            computed = self.backbone(missing_inputs, training=False)

            indices_2d = ops.expand_dims(missing_ids, axis=-1)
            cache_tensor.assign(
                ops.scatter_update(cache_tensor, indices_2d, computed)
            )
            is_cached.assign(
                ops.scatter_update(
                    is_cached,
                    indices_2d,
                    ops.ones_like(missing_ids, dtype="bool"),
                )
            )

        return self.get_cached_representation(idx, is_val=is_val)

    def call(self, inputs=None, idx=None, representation=None, training=False, is_val=False):
        if representation is None:
            if inputs is not None and idx is not None and not self.lock:
                representation = self.get_representation(inputs, idx=idx, is_val=is_val)
            elif idx is not None and not self.lock:
                representation = self.get_cached_representation(idx, is_val=is_val)
            elif inputs is not None:
                representation = self.backbone(inputs, training=False)
            else:
                raise ValueError(
                    "Entweder 'inputs', 'idx' oder 'representation' muss übergeben werden. Im Lock Modus zwingend inputs."
                )
        output1, output2 = self.heads(representation, training=training)
        return [output1, output2, representation]

    def save_cache(self, filepath: Path, is_val=False):
        cache_tensor, is_cached, num_samples = self._get_cache_vars(is_val)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cache_tensor": ops.convert_to_numpy(cache_tensor),
            "is_cached": ops.convert_to_numpy(is_cached),
            "num_samples": num_samples,
            "emb_dim": self.emb_dim,
        }
        with open(filepath, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    def load_cache(self, filepath: Path, is_val=False):
        cache_tensor, is_cached, num_samples = self._get_cache_vars(is_val)
        with open(filepath, "rb") as f:
            payload = pickle.load(f)
        if payload["num_samples"] != num_samples or payload["emb_dim"] != self.emb_dim:
            raise ValueError(
                f"Cache-Dimensionen passen nicht: Datei hat ({payload['num_samples']},"
                f" {payload['emb_dim']}), Modell erwartet ({num_samples}, {self.emb_dim})."
            )
        cache_tensor.assign(payload["cache_tensor"])
        is_cached.assign(payload["is_cached"])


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