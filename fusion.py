import torch
import tensorflow as tf
import keras
import numpy as np
import os
from sklearn.decomposition import PCA
import gc
#for TF2
import tensorflow_probability as tfp
from tensorflow_probability.python.distributions import logistic

from mi_estimators import *
import time
from pathlib import Path
from models import CachedEncoder
from data import DeMuReFusionConfig, DeMuReMIFusionConfig, TrainConfig, WarmUpType


from torch.utils.data import DataLoader


def build_model(config: DeMuReFusionConfig, num_train_samples: int ):

    if isinstance(config, DeMuReMIFusionConfig):
        return DeMuReFusionMI(config, num_train_samples)

    elif isinstance(config, DeMuReFusionConfig):
        return DeMuReFusion(config, num_train_samples)

    else:
        raise TypeError(
            f"Unsupported config type: {type(config).__name__}"
        ) 


class DeMuReFusion():
    """
    Decoupled Multimodal representation fusion. This class integrates multiple
    modalities (e.g., images, text, audio, etc.) into a unified representation space where the 
    shared and modality-specific information is decoupled.

    Attributes:
        encoders (dict): A dictionary of pretrained unimodal encoder models, one for each modality.
                         The key is the modality name identifier.
        decoders (dict): A dictionary of decoder models (not pretrained), one for each modality.
                         The key is the modality name identifier.
        train_ids (list): A list of identifiers for training data, used for indexing or batching.
        z_sizes (dict): Size of latent representation for each modality.
        shared_size (int): Size of the shared represention.
        modality_names (list): A list of names for each modality.
        modality_shapes (dict): The input shape for samples of each modality.
        ckpt_path (str): The path to the checkpoint directory where the model's trained parameters are stored or 
                         loaded from.
        gamma (float): A hyperparameter used for entropy regularization of learnable masks.
        mask (bool): If ture, the framwork uses a trainable masks to learn the optimal size of the latent space.
        beta (float): A hyperparameter for l1 regularization of the masks.
    """
    def __init__(self, config: DeMuReFusionConfig, num_train_samples):

        super(DeMuReFusion, self).__init__()

        self.fusion_config = config
        self.mask = config.mask
        self.z_sizes = config.z_sizes
        self.shared_size = config.shared_size


        self.n_train = num_train_samples
        self.modality_names = config.modality_names
        self.n_modalitites = len(self.modality_names)
        self.modality_shapes = config.modality_shapes

        self.beta = config.beta 
        self.gamma = config.gamma
        self.ckpt_path = config.ckpt_path
        self.representation_fns = config.representation_fns 

        self.posterior_means = {}
        for mod, z_size in self.z_sizes.items():
            self.posterior_means[mod] = tf.Variable(
                tf.random.normal((self.n_train, z_size))
            )

        self.shared_post_mean = tf.Variable(
            tf.random.normal((self.n_train, self.shared_size)),
            trainable=True
        )       

        # Initialize masks
        self.shared_mask = LearnableMask(
            self.shared_size,
            init_mask_val=0,
            initial_temperature=100,
            final_temperature=0.2
        )

        self.modality_masks = {}

        for modality_name, z_size in self.z_sizes.items():
            self.modality_masks[modality_name] = LearnableMask(
                z_size,
                init_mask_val=0,
                initial_temperature=100,
                final_temperature=0.2
            )

        # Initialize pretrained models
        self.encoders = {}
        self.decoders = {}

        for modality_name, modality in config.modalities.items():

            encoder, decoder = self._add_disentangled_heads(
                modality.encoder,
                modality.decoder,
                modality.input_shape,
                z_s_size=self.shared_size,
                z_m_size=modality.zm_size,
                representation_fn=modality.representation_fn,
                trainable=False
            )

            self.encoders[modality_name] = encoder
            self.decoders[modality_name] = decoder

        self.raw_encoder_outputs = {
            mod: {} for mod in self.encoders
        }


    def _set_trainable_mask(self, trainable):
        for modality_name, z_size in self.z_sizes.items():
            self.modality_masks[modality_name].trainable = trainable
        self.shared_mask.trainable = trainable

    def load_encoder_for_inference(self):
        ckpt_path = self.ckpt_path

        for modal_name in self.modality_names:

            encoder = self.encoders[modal_name]

            # 1. Dummy inputs anhand des ursprünglichen Backbones erstellen
            dummy_input = create_encoder_inputs(
                encoder.backbone,
                self.modality_shapes[modal_name]
            )

            # 2. Backbone aufrufen und Representation erzeugen
            representation = encoder.backbone(
                dummy_input,
                training=False
            )

            # 3. Disentanglement-Heads bauen
            encoder.heads(
                representation,
                training=False
            )

            # 4. Gesamten Encoder aufrufen
            encoder(
                dummy_input,
                training=False
            )

            # 5. Gespeicherte Gewichte laden
            weight_path = (
                ckpt_path / f"{modal_name}_encoder.weights.h5"
            )

            encoder.load_weights(weight_path)

            # 6. Encoder für Inferenz einfrieren
            encoder.trainable = False

            # Cache zurücksetzen
            encoder.clear_cache()

            print(f"Loaded encoder: {modal_name}")

        print("All encoder weights successfully loaded.")


    def _add_disentangled_heads(
            self,
            encoder: keras.models.Model,
            decoder: keras.models.Model,
            input_size,
            z_s_size,
            z_m_size,
            representation_fn,
            trainable=False
            ):
        for layer in encoder.layers:
            layer.trainable = trainable

        # 1. Eingefrorenes Backbone (Input -> representation)
        inputs = create_encoder_inputs(encoder, input_size)
        x = encoder(inputs, training=False)
        representation = representation_fn(x)

        backbone_model = keras.models.Model(
            inputs=inputs,
            outputs=representation
        )

        # 2. Trainierbare Heads (representation -> [output1, output2])
        rep_input = keras.layers.Input(
            shape=representation.shape[1:],
            dtype=tf.float32
        )
        output1 = keras.layers.Dense(z_m_size, name='modality')(rep_input)
        output2 = keras.layers.Dense(z_s_size, name='shared')(rep_input)

        heads_model = keras.models.Model(
            inputs=rep_input,
            outputs=[output1, output2]
        )

        # cached encoder uncouples the heads from the backbone during training and uses caching 
        # for bigger batch size and faster training with big Transformer models 
        encoder = CachedEncoder(
            backbone=backbone_model,
            heads=heads_model
        )
        dummy_inputs = tf.nest.map_structure(
            lambda t: tf.zeros(
                (1, *(d if d is not None else 16 for d in t.shape[1:])), 
                dtype=t.dtype
            ),
            inputs
        )
        _ = encoder(dummy_inputs, training=False)
        
        encoder.clear_cache()
                
        base_decoder = decoder
        reps = keras.layers.Input(
            shape=(z_m_size + z_s_size,),
            dtype=tf.float32
        )
        x1 = keras.layers.Dense(256, name='fusion')(reps)
        reconst = base_decoder(x1)

        decoder = keras.models.Model(
            inputs=reps,
            outputs=reconst
        )

        return encoder, decoder

    def load_from_checkpoint(self):
        ckpt_path = self.ckpt_path
        for modal_name in (self.modality_names):
            self.encoders[modal_name].load_weights(ckpt_path / f"{modal_name}_encoder.weights.h5")
            self.decoders[modal_name].load_weights(ckpt_path / f"{modal_name}_decoder.weights.h5")
            self.posterior_means[modal_name] = np.load(ckpt_path / f"modality_z_{modal_name}.npy")
            self.modality_masks[modal_name].mask_logits = np.load(ckpt_path / f"mask_{modal_name}.npy")
            self.modality_masks[modal_name].binary_mask = np.load(ckpt_path / f"mask_{modal_name}_bin.npy")
            self.modality_masks[modal_name].temperature = 0.2
            self.modality_masks[modal_name].trainable = False
            print('Percentage of selected features for %s: '%modal_name, tf.math.reduce_sum(self.modality_masks[modal_name].binary_mask)/self.z_sizes[modal_name])
            print(tf.sigmoid(self.modality_masks[modal_name].mask_logits))
        self.shared_post_mean = np.load(ckpt_path / "shared_z.npy")
        self.shared_mask.mask_logits = np.load(ckpt_path / "shared_mask.npy")
        self.shared_mask.binary_mask = np.load(ckpt_path / "shared_mask_bin.npy")
        self.shared_mask.temperature = 0.2
        self.shared_mask.trainable = False
        self._set_trainable_mask(trainable=False)
        self.shared_size_masked = int(np.sum(self.shared_mask.binary_mask))
        print('Percentage of selected features for shared z: ', tf.math.reduce_sum(self.shared_mask.binary_mask)/self.shared_size)
        print(np.array(tf.sigmoid(self.shared_mask.mask_logits)).tolist())

    def load_from_tf_checkpoint(self, iter_round=4, enc_extra_training = False):

        checkpoint = tf.train.Checkpoint(
            encoders=self.encoders,
            decoders=self.decoders,
            shared_post_mean=self.shared_post_mean,
            posterior_means=self.posterior_means,
            shared_mask=self.shared_mask,
            modality_masks=self.modality_masks
        )
        if enc_extra_training: 
            path = self.ckpt_path / f"fusion_checkpoint_iter{iter_round}_extra_enc_training"
        else: 
            path = self.ckpt_path / f"fusion_checkpoint_iter{iter_round}"

        status = checkpoint.read(str(path))
        status.assert_consumed()

        print(f"Checkpoint restored: {path}")
    
    def train(self, trainloader:DataLoader, config: TrainConfig):
        lr_enc=config.lr_enc
        lr_dec=config.lr_dec
        epochs_enc=config.epochs_enc
        epochs_dec=config.epochs_dec
        iteration_count=config.iteration_count
        temp_annealing= config.temp_annealing_type
        no_mask_epochs=config.no_mask_epochs
        extra_encoder_training=config.extra_encoder_training

        dec_loss, enc_loss, shared_loss, m_loss = [], [], [], []
        shared_mask = []
        modality_specific_masks = {mod: [] for mod in self.modality_names}
        optimizer_1 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        optimizer_2 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        optimizer_3 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        optimizer_4 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        optimizer_encoder_1 = tf.keras.optimizers.Adam(learning_rate=lr_enc, clipvalue=1)
        optimizer_encoder_2 = tf.keras.optimizers.Adam(learning_rate=lr_enc, clipvalue=1)

        # Run the first round without the masking
        if no_mask_epochs is not None and self.mask is True:
            self.mask = False
            print("modality latent...", flush=True)
            m_loss.extend(self.optimize_modality_latent(trainloader, lr_dec, no_mask_epochs, [optimizer_1,optimizer_2]))
            print("shared latent...", flush=True)
            shared_loss.extend(self.optimize_shared_latent(trainloader, lr_dec, no_mask_epochs, [optimizer_3,optimizer_4]))
            print("Encoder...", flush=True)
            enc_loss.extend(self.train_encoder(trainloader, lr_enc, no_mask_epochs, [optimizer_encoder_1, optimizer_encoder_2]))
            optimizer_1 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            optimizer_2 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            optimizer_3 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            optimizer_4 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            self.mask = True

        for iter_round in range(iteration_count):
            start = time.perf_counter()
            print("Starting modality optimization...", flush=True)
            m_loss.extend(self.optimize_modality_latent(trainloader, lr_dec, epochs_dec, [optimizer_1,optimizer_2]))
            print(
                f"Modality optimization: {time.perf_counter() - start:.2f}s",
                flush=True
            )

            start = time.perf_counter()
            print("Starting shared optimization...", flush=True)
            shared_loss.extend(self.optimize_shared_latent(trainloader, lr_dec, epochs_dec, [optimizer_3,optimizer_4]))
            print(
                f"Shared optimization: {time.perf_counter() - start:.2f}s",
                flush=True
            )
            start = time.perf_counter()
            print("Starting encoder training...", flush=True)

            enc_loss.extend(self.train_encoder(trainloader, lr_enc, epochs_enc, [optimizer_encoder_1, optimizer_encoder_2]))
            print(
                f"Encoder training: {time.perf_counter() - start:.2f}s",
                flush=True
            )
            
            # Annealing and recording temperature
            for modality_name, z_size in self.z_sizes.items():
                self._anneal_temperature(modality_name=modality_name, annealing_strategy=temp_annealing, iter_round=iter_round, n_rounds=iteration_count)
                modality_specific_masks[modality_name].append(self.modality_masks[modality_name].binary_mask.numpy())
            self._anneal_temperature(modality_name='shared', annealing_strategy=temp_annealing, iter_round=iter_round, n_rounds=iteration_count)           
            shared_mask.append(self.shared_mask.binary_mask.numpy()) 
            tf.keras.backend.clear_session()
            gc.collect() 
            # Prepare the data as a dictionary or list of lists
            np.savez(self.ckpt_path / "train_tracker.npz", modality_loss=m_loss, shared_loss=shared_loss, 
                    encoder_loss=enc_loss, shared_mask=np.stack(shared_mask),
                    m1_mask= np.stack(modality_specific_masks[self.modality_names[0]]),
                    m2_mask= np.stack(modality_specific_masks[self.modality_names[1]]))

            checkpoint = tf.train.Checkpoint(
                encoders=self.encoders,
                decoders=self.decoders,
                shared_post_mean=self.shared_post_mean,
                posterior_means=self.posterior_means,
                shared_mask=self.shared_mask,
                modality_masks=self.modality_masks
            )

            checkpoint.write(str(self.ckpt_path / f"fusion_checkpoint_iter{iter_round}"))

        if extra_encoder_training is not None:
            enc_loss.extend(self.train_encoder(trainloader, lr_enc, extra_encoder_training, [optimizer_encoder_1, optimizer_encoder_2]))
            np.savez(self.ckpt_path / "train_tracker_enc.npz", modality_loss=m_loss, shared_loss=shared_loss, 
                        encoder_loss=enc_loss, shared_mask=np.stack(shared_mask),
                        m1_mask= np.stack(modality_specific_masks[self.modality_names[0]]),
                        m2_mask= np.stack(modality_specific_masks[self.modality_names[1]])) 
            checkpoint = tf.train.Checkpoint(
                            encoders=self.encoders,
                            decoders=self.decoders,
                            shared_post_mean=self.shared_post_mean,
                            posterior_means=self.posterior_means,
                            shared_mask=self.shared_mask,
                            modality_masks=self.modality_masks
                        )
            
            checkpoint.write(str(self.ckpt_path / f"fusion_checkpoint_iter{iter_round}_extra_enc_training"))
        return dec_loss, enc_loss, shared_loss, m_loss
    
    def _anneal_temperature(self, modality_name, annealing_strategy, iter_round, n_rounds):
        if modality_name=='shared':
            if annealing_strategy=='exponential':
                anneal_rate_shared = -np.log(self.shared_mask.final_temperature / self.shared_mask.initial_temperature) / (n_rounds-1)
                self.shared_mask.temperature = tf.convert_to_tensor(self.shared_mask.initial_temperature * np.exp(-anneal_rate_shared*(iter_round)), dtype=tf.float32) 
            elif annealing_strategy=='linear':
                anneal_rate_shared = (self.shared_mask.final_temperature - self.shared_mask.initial_temperature) / (n_rounds-1)
                self.shared_mask.temperature = self.shared_mask.initial_temperature - anneal_rate_shared*iter_round       
        else:
            initial_temperature = self.modality_masks[modality_name].initial_temperature
            final_temperature = self.modality_masks[modality_name].final_temperature
            if annealing_strategy=='exponential':
                anneal_rate = -np.log(final_temperature / initial_temperature) / (n_rounds-1)
                self.modality_masks[modality_name].temperature = tf.convert_to_tensor(initial_temperature * np.exp(-anneal_rate*(iter_round)), dtype=tf.float32)
            elif annealing_strategy=='linear':
                anneal_rate = (final_temperature - initial_temperature) / (n_rounds-1)
                self.modality_masks[modality_name].temperature = initial_temperature - anneal_rate*iter_round


    def optimize_modality_latent(self, trainloader, lr, n_epochs, optimizers):
            loss_fn = tf.keras.losses.MeanSquaredError()
            loss_trend = []  
            if self.mask:
                for modality_name in self.modality_names:
                    self.modality_masks[modality_name].trainable = False
                self.shared_mask.trainable = True
            
            for epoch in range(n_epochs):
                batch_ind = 0
                epoch_loss = []
                for data in trainloader:
                    batch_loss = 0
                    batch_ids = data["id"]
                    for m_ind, (mod, z) in enumerate(self.posterior_means.items()):
                        # calling the encoders with ids for caching 
                        x_m = convert_modality_input(data, mod)
                        _, _, target_representation = self.encoders[mod](x_m, idx=batch_ids, training=False)
                        prev_modality = self.modality_names[m_ind-1 if m_ind>0 else self.n_modalitites-1]
                        prev_input = convert_modality_input(data, prev_modality)
                        _, z_s_other, _ = self.encoders[prev_modality](prev_input, idx = batch_ids, training=False)
                    
                        with tf.GradientTape() as tape:
                            loss = 0
                            trainable_var = [self.shared_mask.mask_logits] if (self.mask) else []

                            # draw from the distribution by adding noise 

                            batch_size = target_representation.shape[0]
                            noise_m = tf.random.normal(shape=(batch_size ,self.z_sizes[mod]), mean=0.0, stddev=0.1)
                            noise_s = tf.random.normal(shape=(batch_size ,self.shared_size), mean=0.0, stddev=0.1)

                            z_s_other = z_s_other+noise_s
                            z_m = z[batch_ind:batch_ind+batch_size]+noise_m
                            mse = self.posterior_means[mod][batch_ind:batch_ind+batch_size]**2
                            if self.mask:
                                loss += (0.1*self.beta*(self.shared_mask.l1())+self.gamma*(self.shared_mask.entropy_regularization())) 
                                z_s_other = self.shared_mask(z_s_other)
                                z_m = self.modality_masks[mod](z_m)
                            reconst = self.decoders[mod](tf.concat([z_m, z_s_other], -1))
                            # loss for embedding is using the calculated target before
                            loss += loss_fn(target_representation, reconst)

                            loss += 0.01*tf.reduce_mean(mse)
                            trainable_var.extend([self.posterior_means[mod]])
                            trainable_var.extend(self.decoders[mod].trainable_variables)
                        gradients = tape.gradient(loss, trainable_var)
                        optimizers[m_ind].apply_gradients(zip(gradients, trainable_var))
                        batch_loss += loss.numpy()
                        del tape
                    batch_ind += batch_size     
                    epoch_loss.append(batch_loss) 
                loss_trend.append(np.mean(epoch_loss))      
            if not np.isnan(loss.numpy()):
                np.save(
                    self.ckpt_path / "shared_mask",
                    self.shared_mask.mask_logits.numpy()
                )

                np.save(
                    self.ckpt_path / "shared_mask_bin",
                    self.shared_mask.binary_mask.numpy()
                )

                for mod, zm in self.posterior_means.items():
                    self.decoders[mod].save_weights(
                        self.ckpt_path / f"{mod}_decoder.weights.h5"
                    )

                    np.save(
                        self.ckpt_path / f"modality_z_{mod}",
                        zm.numpy()
                    )
            return loss_trend
    
    def optimize_shared_latent(self, trainloader, lr, n_epochs, optimizers):
        loss_fn = tf.keras.losses.MeanSquaredError()
        loss_trend = []
        if self.mask:
            for modality_name in self.modality_names:
                self.modality_masks[modality_name].trainable = True
            self.shared_mask.trainable = False
        for epoch in range(n_epochs):
            batch_ind = 0
            epoch_loss = []
            for data in trainloader:
                batch_loss = 0
                batch_ids = data["id"]
                for m_ind, (mod, z) in enumerate(self.posterior_means.items()):
                    x_m = convert_modality_input(data, mod)

                    _, _, target_representation = self.encoders[mod](x_m, idx=batch_ids, training=False)
                    with tf.GradientTape() as tape:
                        trainable_var = [self.shared_post_mean]

                        #target_representation = self.generate_target_representation(data, mod)

                        batch_size = target_representation.shape[0]
                        mse = self.shared_post_mean[batch_ind:batch_ind+batch_size]**2           
                        noise_m = tf.random.normal(shape=(batch_size ,self.z_sizes[mod]), mean=0.0, stddev=0.1)
                        noise_s = tf.random.normal(shape=(batch_size ,self.shared_size), mean=0.0, stddev=0.1)
                        z_m = z[batch_ind:batch_ind+batch_size]+noise_m
                        z_s = self.shared_post_mean[batch_ind:batch_ind+batch_size]+noise_s
                        if self.mask:
                            z_m = self.modality_masks[mod](z_m)
                            z_s = self.shared_mask(z_s)
                        loss = 0.01*tf.reduce_mean(mse)
                        reconst = self.decoders[mod](tf.concat([z_m, z_s], -1))
                        loss += loss_fn(target_representation,reconst)
                        # loss += 0.01*self._frobenius_distance_cosine(z_m, z_s)
                        trainable_var.extend(self.decoders[mod].trainable_variables)
                        if self.mask:
                            trainable_var.extend([self.modality_masks[mod].mask_logits])
                            loss += self.beta*(self.modality_masks[mod].l1()) + (self.gamma*self.modality_masks[mod].entropy_regularization())
                    gradients = tape.gradient(loss, trainable_var)
                    optimizers[m_ind].apply_gradients(zip(gradients, trainable_var))
                    batch_loss += loss.numpy()
                    del tape 
                batch_ind += batch_size 
                epoch_loss.append(batch_loss) 
            loss_trend.append(np.mean(epoch_loss))  
        if not np.isnan(loss.numpy()):
            for mod, zm in self.posterior_means.items():
                self.decoders[mod].save_weights(
                    self.ckpt_path / f"{mod}_decoder.weights.h5"
                )

                np.save(
                    self.ckpt_path / f"mask_{mod}",
                    self.modality_masks[mod].mask_logits.numpy()
                )

                np.save(
                    self.ckpt_path / f"mask_{mod}_bin",
                    self.modality_masks[mod].binary_mask.numpy()
                )

            np.save(
                self.ckpt_path / "shared_z",
                self.shared_post_mean.numpy()
            )
        return loss_trend
    
    def train_encoder(self, trainloader, lr, n_epochs, optimizers):
        loss_trend = []
        self._set_trainable_mask(trainable=False)
        for epoch in range(n_epochs):
            batch_ind = 0
            epoch_loss = []
            for data in trainloader:
                batch_loss = 0
                batch_ids = data["id"]
                for m_ind, (mod, encoder) in  enumerate(self.encoders.items()):
                    x_m = convert_modality_input(data, mod)
                    
                    
                    # caching inside the encoder and getting the representation from the backbone
                    # to feed it into the heads inside the taped gradient to not store the backbone for backprop 
                    # results in faster training with higher batchsize  
                    rep = encoder.get_representation(x_m, idx=batch_ids)
                    batch_size = rep.shape[0]
                    with tf.GradientTape() as tape:
                        z_m, z_s, _ = encoder(inputs = x_m, representation = rep)
                        shared_mse = (self.shared_post_mean[batch_ind:batch_ind+batch_size] - z_s)**2
                        mod_mse = (self.posterior_means[mod][batch_ind:batch_ind+batch_size]-z_m)**2
                        shared_loss = tf.reduce_sum(self.shared_mask(shared_mse), -1)/tf.reduce_sum(self.shared_mask.binary_mask)
                        modality_loss = tf.reduce_sum(self.modality_masks[mod](mod_mse), -1)/tf.reduce_sum(self.modality_masks[mod].binary_mask)
                        loss = 10*tf.reduce_mean(shared_loss) + tf.reduce_mean(modality_loss)
                        trainable_var = encoder.trainable_variables
                    gradients = tape.gradient(loss, trainable_var)
                    optimizers[m_ind].apply_gradients(zip(gradients, trainable_var))
                    del tape
                batch_loss += loss.numpy()
                batch_ind += batch_size 
                epoch_loss.append(batch_loss)
            loss_trend.append(np.mean(epoch_loss))  
        if not np.isnan(loss.numpy()):
            for (mod, encoder) in self.encoders.items():
                encoder.save_weights(self.ckpt_path / f"{mod}_encoder.weights.h5")
        return loss_trend
    
    def merge_representations(self, x_batch):
        self._set_trainable_mask(trainable=False)
        z_m_all, z_s_all = [], []
        for mod, encoder in (self.encoders).items():
            z_m, z_s, _ = encoder(tf.convert_to_tensor(x_batch[mod]))
            modality_mask = self.modality_masks[mod].binary_mask
            z_m = np.take(z_m, np.argwhere(modality_mask==1)[:,0], axis=1)
            z_m_all.append(z_m)
            shared_mask = self.shared_mask.binary_mask
            z_s = np.take(z_s, np.argwhere(shared_mask==1)[:,0], axis=1)
            z_s_all.append(z_s)
        z = tf.concat(z_m_all+[tf.reduce_mean(z_s_all, 0)], axis=-1)
        return z

    def generate_sample(self, x_batch, ind, ref_modality, target_modality, variation=False, n_samples=1, n_pca=0):
        self._set_trainable_mask(trainable=False)
        x_m = tf.convert_to_tensor(x_batch[ref_modality][ind])
        # Learn the shared space using reference modality
        z_ref, z_s, _ = self.encoders[ref_modality](tf.expand_dims(x_m,0))
        z_s = self.shared_mask(z_s)
        z_ref = self.modality_masks[ref_modality](z_ref)
        if variation:
            # Pick the top PCA samples of the missing modality (from its distribution)
            modality_mask = self.modality_masks[target_modality].binary_mask
            pca_m = PCA(n_components=int(np.sum(modality_mask)), svd_solver='full')
            low_dim_data = np.take(self.posterior_means[target_modality], np.argwhere(modality_mask==1)[:,0], axis=1)
            z_m_projected = pca_m.fit_transform(low_dim_data)
            max_pc_zs_inds = z_m_projected[:,n_pca].argsort()[-n_samples:]
            min_pc_zs_inds = z_m_projected[:,n_pca].argsort()[:n_samples]
            top_pos_samples_m = np.take(self.posterior_means[target_modality], max_pc_zs_inds, 0)
            top_neg_samples_m = np.take(self.posterior_means[target_modality], min_pc_zs_inds, 0)       
            modality_mask = self.modality_masks[target_modality].binary_mask
            top_pos_samples_m = self.modality_masks[target_modality](top_pos_samples_m)
            top_neg_samples_m = self.modality_masks[target_modality](top_neg_samples_m)
            z_m = tf.concat((top_pos_samples_m,top_neg_samples_m), 0)
            z_s = tf.repeat(z_s, len(z_m), 0)
            reconst_sample = self.decoders[target_modality](tf.concat([z_m, z_s], -1))
            return reconst_sample, list(max_pc_zs_inds), list(min_pc_zs_inds)
        else:
            # Generate most likely pairs for a reference sample
            z_ref_m = self.modality_masks[ref_modality](self.posterior_means[ref_modality])
            z_ref_s = self.shared_mask(self.shared_post_mean)
            z_ref_dist = tf.concat([z_ref_m, z_ref_s], -1)
            z_ref = tf.concat([z_ref, z_s], -1)
            # Normalize 
            z_ref = tf.nn.l2_normalize(z_ref, axis=1)  # Shape: (1, D)
            z_ref_dist = tf.nn.l2_normalize(z_ref_dist, axis=1)  # Shape: (N, D)
            # Compute cosine similarity
            cosine_similarity = tf.matmul(z_ref_dist, z_ref, transpose_b=True)
            cosine_similarity = tf.reshape(cosine_similarity, shape=(len(z_ref_dist),))  # Shape: (N,)
            # Find the top k most similar embeddings
            sample_probs = cosine_similarity/tf.reduce_sum(cosine_similarity)
            _, top_k_indices = tf.nn.top_k(cosine_similarity, k=n_samples)
            similar_samples = np.take(self.posterior_means[target_modality], top_k_indices, 0)
            similar_sample_probs = np.take(sample_probs, top_k_indices, 0)
            z_m = self.modality_masks[target_modality](similar_samples)
            z_s = tf.repeat(z_s, len(z_m), 0)
            reconst_sample = self.decoders[target_modality](tf.concat([z_m, z_s], -1))
            return reconst_sample, similar_sample_probs, x_m

    def encode(self, x_batch, remove_masks=False):
        self._set_trainable_mask(trainable=False)
        z_m_all, z_s_all = {}, {}
        for mod, encoder in (self.encoders).items():
            x_m = tf.convert_to_tensor(x_batch[mod])
            z_m, z_s, _ = encoder(x_m)
            if self.mask:
                if remove_masks:
                    modality_mask = self.modality_masks[mod].binary_mask
                    z_m_all[mod] = np.take(z_m, np.argwhere(modality_mask==1)[:,0], axis=1)
                    shared_mask = self.shared_mask.binary_mask
                    z_s_all[mod] = np.take(z_s, np.argwhere(shared_mask==1)[:,0], axis=1)
                else:
                    z_s_all[mod] = self.shared_mask(z_s)
                    z_m_all[mod] = self.modality_masks[mod](z_m)
            else:
                z_s_all[mod] = z_s
                z_m_all[mod] = z_m
        return z_s_all, z_m_all

    def decode(self, z_s_all=None, z_m_all=None):
        self._set_trainable_mask(trainable=False)
        x_recon = {}
        if z_s_all is None and z_m_all is None: # reconstruct an image from the posterior latent
            for m_ind, (mod, decoder) in enumerate((self.decoders).items()):
                if self.mask:
                    x_recon[mod] = decoder(tf.concat([self.modality_masks[mod](self.posterior_means[mod][:5]), 
                                                          self.shared_mask(self.shared_post_mean[:5])], -1))
                else:
                    x_recon[mod] = decoder(tf.concat([self.posterior_means[mod][:5], self.shared_post_mean[:5]], -1))
        else:
            for m_ind, (mod, decoder) in enumerate((self.decoders).items()):
                if self.mask:
                    x_recon[mod] = decoder(tf.concat([self.modality_masks[mod](z_m_all[mod]), 
                                                        self.shared_mask(z_s_all[mod])], -1))
                else:
                    x_recon[mod] = decoder(tf.concat([z_m_all[mod], z_s_all[mod]], -1))
        return x_recon

    def _frobenius_distance_cosine(self, X, Y):
        # Normalize the samples to ensure vectors have unit length
        X_normalized = X / np.linalg.norm(X, axis=1, keepdims=True)
        Y_normalized = Y / np.linalg.norm(Y, axis=1, keepdims=True)

        # Compute the cosine similarity matrix between X and Y
        cosine_similarity_matrix = np.dot(X_normalized, Y_normalized.T)

        # Compute the Frobenius norm of the cosine similarity matrix
        frobenius_norm = np.linalg.norm(cosine_similarity_matrix, ord='fro')

        return frobenius_norm

    def get_encoder_outputs(self, dataloader):
        print("TYPE:", type(dataloader), flush=True)
        outputs = {
            mod: {}
            for mod in self.modality_names
        }

        self.clear_encoder_caches()
        for data in dataloader:
            idx = data["id"]
            for mod, encoder in self.encoders.items():
                x_m = convert_modality_input(data, mod)
                z_m, z_s, _ = encoder(x_m, training=False)

                z_m_masked = self.modality_masks[mod].binary_mask * z_m
                z_s_masked = self.shared_mask.binary_mask * z_s
                z_m = z_m.numpy()
                z_s = z_s.numpy()
                indices = idx.numpy()


                for i, sample_idx in enumerate(indices):
                    outputs[mod][int(sample_idx)] = {
                        "shared": z_s[i],
                        "specific": z_m[i],
                        "shared_masked": z_s_masked[i],
                        "specific_masked": z_m_masked[i]
                    }

        return outputs

    def clear_encoder_caches(self):
        for encoder in self.encoders.values():
            if hasattr(encoder, "clear_cache"):
                encoder.clear_cache()


from fvcore.common.param_scheduler import LinearParamScheduler, ConstantParamScheduler, CompositeParamScheduler
from data import TrainConfig, DeMuReMIFusionConfig

class BetaWarmUpScheduler(): 
    def __init__(self, train_config: TrainConfig, fusion_config: DeMuReMIFusionConfig):
        self.iterations = train_config.iteration_count
        self.epochs_dec = train_config.epochs_dec
        self.epochs_enc = train_config.epochs_enc
        self.warmup_type= fusion_config.warmup_type
        self.l1_end_value = fusion_config.l1
        self.l2_end_value = fusion_config.l2
        self.burn_duration = fusion_config.burn_duration
        self.current_l1 = 0 
        self.curretn_l2 = 0 
        self.scheduler_l1: CompositeParamScheduler = self.build_scheduler(start_value=0,
                                                                          end_value=self.l1_end_value)
        self.scheduler_l2: CompositeParamScheduler = self.build_scheduler(start_value=0,
                                                                          end_value=self.l2_end_value)

    
    def build_scheduler(self, start_value, end_value):
        burn = ConstantParamScheduler(value=0)

        if self.warmup_type.value == "linear_burn":
            ramp= LinearParamScheduler(start_value=start_value,
                                        end_value=end_value)

        else: 
            ramp = ConstantParamScheduler(end_value)

        return CompositeParamScheduler(
            schedulers=[burn, ramp],
            lengths=[self.burn_duration, 1-self.burn_duration],
            interval_scaling=['rescaled', 'rescaled']
        )


    def schedule_l1(self, current_outer_iter, current_epoch): 
        return self.scheduler_l1(self.where(current_outer_iter, current_epoch))

    def schedule_l2(self, current_outer_iter, current_epoch): 
        return self.scheduler_l2(self.where(current_outer_iter, current_epoch))

    def where(self, current_outer_iter, current_epoch) -> float:
        """
        current_epcoh is expected to be the number of total epochs over all the optimization stages. 
        """
        total_epochs_per_iter = self.epochs_enc + self.epochs_enc + self.epochs_dec 
        total_steps = self.iterations * total_epochs_per_iter
        curr = current_outer_iter * current_epoch 
        return float(curr/total_steps)

            
    
class DeMuReFusionMI(DeMuReFusion): 
    """
    implements a Mutual Information Loss function for the recreation error 
    with a CLUB and InfoNCE based Mutual Information estimation based on the batch size. 
    The Loss function is described as following: 
    L = L_recreation + l_1 * MI(Z_shared ; Z_specific) - l_2 * MI(Z_mod1 ; Z_mod2)
    The first additional Term is minimizing MI between the shared and specific Information in the same modality. 
    The second term maximizes MI cross modality between the shared modalities.  
    """
    def __init__(self, config: DeMuReMIFusionConfig, num_train_samples):
    
        super(DeMuReFusion, self).__init__(config, num_train_samples)
        
        self.mask = config.mask
        self.z_sizes = config.z_sizes
        self.shared_size = config.shared_size


        self.n_train = num_train_samples
        self.modality_names = config.modality_names
        self.n_modalitites = len(self.modality_names)
        self.modality_shapes = config.modality_shapes

        self.beta = config.beta 
        self.gamma = config.gamma
        self.ckpt_path = config.ckpt_path
        self.representation_fns = config.representation_fns 

        self.mi_num_iter = config.mi_num_iter
        self.mi_lr = config.mi_lr
        self.l1 = config.l1 # amount of MI between shared und specific on the Loss function 
        self.l2 = config.l2 

        # Dictionaries for the specific-vs-shared estimators (CLUB)
        self.mi_estimators = {}
        self.mi_optimizers = {}

        # 1. Shared MI estimator: maximizes MI between shared modalities -> uses InfoNCE
        # Both inputs have dimension self.shared_size
        shared_hidden_size = max(
            64,
            min(256, 2 * self.shared_size)
        )

        self.shared_mi_estimator = InfoNCE(
            x_dim=self.shared_size,
            y_dim=self.shared_size,
            hidden_size=shared_hidden_size
        )

        self.shared_mi_optimizer = tf.keras.optimizers.Adam(learning_rate=self.mi_lr)

        # 2. Modality-specific MI estimators: minimizes MI between specific (x) and shared (y) -> uses CLUB
        for mod_name, z_size in self.z_sizes.items():
            specific_dim = z_size
            shared_dim = self.shared_size

            hidden_size = max(
                64,
                min(256, 2 * max(shared_dim, specific_dim))
            )

            # Note: x_dim = specific_dim, y_dim = shared_dim to match estimator(z_m, z_s)
            self.mi_estimators[mod_name] = CLUB(
                x_dim=specific_dim,
                y_dim=shared_dim,
                hidden_size=hidden_size
            )

            self.mi_optimizers[mod_name] = tf.keras.optimizers.Adam(learning_rate=self.mi_lr)



    def optimize_modality_latent(self,
                                 trainloader,
                                 n_epochs,
                                 current_iter: int,
                                 optimizers: list,
                                 l1_scheduler: BetaWarmUpScheduler):
        loss_fn = tf.keras.losses.MeanSquaredError()
        loss_trend = []  
        if self.mask:
            for modality_name in self.modality_names:
                self.modality_masks[modality_name].trainable = False
            self.shared_mask.trainable = True
        
        for epoch in range(n_epochs):
            batch_ind = 0
            epoch_loss = []
            for data in trainloader:
                batch_loss = 0
                batch_ids = data["id"]
                for m_ind, (mod, z) in enumerate(self.posterior_means.items()):
                    mutual_info_est = 0 
                    # calling the encoders with ids for caching 
                    x_m = convert_modality_input(data, mod)
                    _, _, target_representation = self.encoders[mod](x_m, idx=batch_ids, training=False)
                    prev_modality = self.modality_names[m_ind-1 if m_ind>0 else self.n_modalitites-1]
                    prev_input = convert_modality_input(data, prev_modality)
                    _, z_s_other, _ = self.encoders[prev_modality](prev_input, idx = batch_ids, training=False)
                
                    with tf.GradientTape() as tape:
                        loss = 0
                        trainable_var = [self.shared_mask.mask_logits] if (self.mask) else []

                        # noise regularisation 

                        batch_size = target_representation.shape[0]
                        noise_m = tf.random.normal(shape=(batch_size ,self.z_sizes[mod]), mean=0.0, stddev=0.1)
                        noise_s = tf.random.normal(shape=(batch_size ,self.shared_size), mean=0.0, stddev=0.1)

                        z_s_other = z_s_other+noise_s
                        z_m = z[batch_ind:batch_ind+batch_size]+noise_m
                        mse = self.posterior_means[mod][batch_ind:batch_ind+batch_size]**2
                        if self.mask:
                            loss += (0.1*self.beta*(self.shared_mask.l1())+self.gamma*(self.shared_mask.entropy_regularization())) 
                            z_s_other = self.shared_mask(z_s_other)
                            z_m = self.modality_masks[mod](z_m)
                        reconst = self.decoders[mod](tf.concat([z_m, z_s_other], -1))


                        # MI estimation for every modality = mean posterior_m 
                        if l1_scheduler.where(current_iter,epoch) < l1_scheduler.burn_duration:
                            mutual_info_est = 0 
                        else: 
                            mutual_info_est = self.mi_estimators[mod](z_m, z_s_other, training=False)
                        
                        
                        # loss for embedding is using the calculated target before
                        loss += loss_fn(target_representation, reconst)

                        loss += 0.01*tf.reduce_mean(mse)

                        # extended loss 

                        loss += l1_scheduler.schedule_l1(current_iter, epoch) * (mutual_info_est/self.n_modalitites)


                        trainable_var.extend([self.posterior_means[mod]])
                        trainable_var.extend(self.decoders[mod].trainable_variables)

                    gradients = tape.gradient(loss, trainable_var)
                    optimizers[m_ind].apply_gradients(zip(gradients, trainable_var))
                    batch_loss += loss.numpy()
                    del tape

                    # MI estimator retrain to fit to changed latent space 
                    # club estimates latent due to conditional propbability 
                    # --> direction of inputs is relevant 
                    # want to est MI based on model p(specific | shared) of the updated MI upper bound 

                    z_m_updated = self.posterior_means[mod][batch_ind:batch_ind+batch_size] + noise_m
                    self.train_CLUB(mod, z_m_updated, z_s_other)


                batch_ind += batch_size     
                epoch_loss.append(batch_loss) 
            loss_trend.append(np.mean(epoch_loss))      
        if not np.isnan(loss.numpy()):
            np.save(
                self.ckpt_path / "shared_mask",
                self.shared_mask.mask_logits.numpy()
            )

            np.save(
                self.ckpt_path / "shared_mask_bin",
                self.shared_mask.binary_mask.numpy()
            )

            for mod, zm in self.posterior_means.items():
                self.decoders[mod].save_weights(
                    self.ckpt_path / f"{mod}_decoder.weights.h5"
                )

                np.save(
                    self.ckpt_path / f"modality_z_{mod}",
                    zm.numpy()
                )
        return loss_trend


    def train_encoder(self,
                      trainloader,
                      n_epochs,
                      current_iter: int,
                      optimizers: list,
                      l2_scheduler: BetaWarmUpScheduler
                      ):

            loss_trend = []
            self._set_trainable_mask(trainable=False)
            for epoch in range(n_epochs):
                batch_ind = 0
                epoch_loss = []
                for data in trainloader:
                    batch_loss = 0
                    batch_ids = data["id"]
                    for m_ind, (mod, encoder) in  enumerate(self.encoders.items()):
                        x_m = convert_modality_input(data, mod)
                        
                        
                        # caching inside the encoder and getting the representation from the backbone
                        # to feed it into the heads inside the taped gradient to not store the backbone for backprop 
                        # results in faster training with higher batchsize  
                        rep = encoder.get_representation(x_m, idx=batch_ids)
                        batch_size = rep.shape[0]

                        prev_modality = self.modality_names[m_ind-1 if m_ind>0 else self.n_modalitites-1]
                        prev_input = convert_modality_input(data, prev_modality)
                        _, z_s_other, _ = self.encoders[prev_modality](prev_input, idx = batch_ids, training=False)
                        
                        with tf.GradientTape() as tape:

                            z_m, z_s, _ = encoder(inputs = x_m, representation = rep)
                            shared_mse = (self.shared_post_mean[batch_ind:batch_ind+batch_size] - z_s)**2
                            mod_mse = (self.posterior_means[mod][batch_ind:batch_ind+batch_size]-z_m)**2
                            shared_loss = tf.reduce_sum(self.shared_mask(shared_mse), -1)/tf.reduce_sum(self.shared_mask.binary_mask)
                            modality_loss = tf.reduce_sum(self.modality_masks[mod](mod_mse), -1)/tf.reduce_sum(self.modality_masks[mod].binary_mask)
                            loss = 10*tf.reduce_mean(shared_loss) + tf.reduce_mean(modality_loss)
                            


                            # MI estimation, lower bound for MI maximization with InfoNCE estimator 

                            z_s_masked = self.shared_mask(z_s) if self.mask else z_s
                            z_s_other_masked = self.shared_mask(z_s_other) if self.mask else z_s_other

                            # save forward pass through estimator during burn rate 
                            if l2_scheduler.where(current_iter,epoch) < l2_scheduler.burn_duration:
                                cross_modal_mi_est = 0
                            else:
                                cross_modal_mi_est = self.shared_mi_estimator(z_s_masked, z_s_other_masked, training=False)
                            

                            loss -= l2_scheduler.schedule_l2(current_iter, epoch) * (cross_modal_mi_est / self.n_modalitites)

                            trainable_var = encoder.trainable_variables
                            
                        gradients = tape.gradient(loss, trainable_var)
                        optimizers[m_ind].apply_gradients(zip(gradients, trainable_var))
                        del tape

                        _, z_s_updated, _ = encoder(inputs=x_m, representation=rep, training=False)
                        z_s_updated_masked = self.shared_mask(z_s_updated) if self.mask else z_s_updated

                        # 3. InfoNCE-Schätzer auf dem neuen z_s nachziehen
                        self.train_InfoNCE(z_s_updated_masked, z_s_other_masked)
                        batch_loss += loss.numpy()
                    
                    batch_ind += batch_size 
                    epoch_loss.append(batch_loss)
                loss_trend.append(np.mean(epoch_loss))  
            if not np.isnan(loss.numpy()):
                for (mod, encoder) in self.encoders.items():
                    encoder.save_weights(self.ckpt_path / f"{mod}_encoder.weights.h5")
            return loss_trend

    def train_CLUB(self, mod, x_samples, y_samples):
        # Detach inputs so gradients only update the CLUB estimator, not the encoders/latents
        x_detached = tf.stop_gradient(x_samples)
        y_detached = tf.stop_gradient(y_samples)

        for j in range(self.mi_num_iter):  # e.g., 5 iterations
            with tf.GradientTape() as tape:
                mi_loss = self.mi_estimators[mod].learning_loss(x_detached, y_detached)
            
            gradients = tape.gradient(mi_loss, self.mi_estimators[mod].trainable_variables)
            self.mi_optimizers[mod].apply_gradients(
                zip(gradients, self.mi_estimators[mod].trainable_variables)
            )
        return

    def train_InfoNCE(self, x_samples, y_samples):
        # Detach inputs so gradients only update the InfoNCE critic
        x_detached = tf.stop_gradient(x_samples)
        y_detached = tf.stop_gradient(y_samples)

        for j in range(self.mi_num_iter):
            with tf.GradientTape() as tape:
                mi_loss = self.shared_mi_estimator.learning_loss(x_detached, y_detached)
            
            gradients = tape.gradient(mi_loss, self.shared_mi_estimator.trainable_variables)
            self.shared_mi_optimizer.apply_gradients(
                zip(gradients, self.shared_mi_estimator.trainable_variables)
            )
        return


    def train(self, trainloader: DataLoader, config: TrainConfig):

        scheduler = BetaWarmUpScheduler(train_config=config, fusion_config=self.fusion_config)

        lr_enc=config.lr_enc
        lr_dec=config.lr_dec
        epochs_enc=config.epochs_enc
        epochs_dec=config.epochs_dec
        iteration_count=config.iteration_count
        temp_annealing= config.temp_annealing_type
        no_mask_epochs=config.no_mask_epochs
        extra_encoder_training=config.extra_encoder_training

        dec_loss, enc_loss, shared_loss, m_loss = [], [], [], []
        shared_mask = []
        modality_specific_masks = {mod: [] for mod in self.modality_names}
        optimizer_1 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        optimizer_2 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        optimizer_3 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        optimizer_4 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        optimizer_encoder_1 = tf.keras.optimizers.Adam(learning_rate=lr_enc, clipvalue=1)
        optimizer_encoder_2 = tf.keras.optimizers.Adam(learning_rate=lr_enc, clipvalue=1)

        # Run the first round without the masking
        if no_mask_epochs is not None and self.mask is True:
            self.mask = False
            print("modality latent...", flush=True)
            m_loss.extend(self.optimize_modality_latent(trainloader,
                                                        no_mask_epochs,
                                                        0,
                                                        [optimizer_1,optimizer_2],
                                                        scheduler))
            print("shared latent...", flush=True)
            shared_loss.extend(self.optimize_shared_latent(trainloader, lr_dec, no_mask_epochs, [optimizer_3,optimizer_4]))
            print("Encoder...", flush=True)
            enc_loss.extend(self.train_encoder(trainloader,
                                               no_mask_epochs,
                                               0,
                                               [optimizer_encoder_1, optimizer_encoder_2],
                                               scheduler))
            optimizer_1 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            optimizer_2 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            optimizer_3 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            optimizer_4 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            self.mask = True

        for iter_round in range(iteration_count):
            start = time.perf_counter()
            print("Starting modality optimization...", flush=True)
            m_loss.extend(self.optimize_modality_latent(trainloader,
                                                        epochs_dec,
                                                        iter_round,
                                                        [optimizer_1,optimizer_2],
                                                        scheduler))
            print(
                f"Modality optimization: {time.perf_counter() - start:.2f}s",
                flush=True
            )

            start = time.perf_counter()
            print("Starting shared optimization...", flush=True)
            shared_loss.extend(self.optimize_shared_latent(trainloader, lr_dec, epochs_dec, [optimizer_3,optimizer_4]))
            print(
                f"Shared optimization: {time.perf_counter() - start:.2f}s",
                flush=True
            )
            start = time.perf_counter()
            print("Starting encoder training...", flush=True)

            enc_loss.extend(self.train_encoder(trainloader,
                                               epochs_enc,
                                               iter_round,
                                               [optimizer_1,optimizer_2],
                                               scheduler))
            print(
                f"Encoder training: {time.perf_counter() - start:.2f}s",
                flush=True
            )
            
            # Annealing and recording temperature
            for modality_name, z_size in self.z_sizes.items():
                self._anneal_temperature(modality_name=modality_name, annealing_strategy=temp_annealing, iter_round=iter_round, n_rounds=iteration_count)
                modality_specific_masks[modality_name].append(self.modality_masks[modality_name].binary_mask.numpy())
            self._anneal_temperature(modality_name='shared', annealing_strategy=temp_annealing, iter_round=iter_round, n_rounds=iteration_count)           
            shared_mask.append(self.shared_mask.binary_mask.numpy()) 
            tf.keras.backend.clear_session()
            gc.collect() 
            # Prepare the data as a dictionary or list of lists
            np.savez(self.ckpt_path / "train_tracker.npz", modality_loss=m_loss, shared_loss=shared_loss, 
                    encoder_loss=enc_loss, shared_mask=np.stack(shared_mask),
                    m1_mask= np.stack(modality_specific_masks[self.modality_names[0]]),
                    m2_mask= np.stack(modality_specific_masks[self.modality_names[1]]))

            checkpoint = tf.train.Checkpoint(
                encoders=self.encoders,
                decoders=self.decoders,
                shared_post_mean=self.shared_post_mean,
                posterior_means=self.posterior_means,
                shared_mask=self.shared_mask,
                modality_masks=self.modality_masks
            )

            checkpoint.write(str(self.ckpt_path / f"fusion_checkpoint_iter{iter_round}"))

        if extra_encoder_training is not None:
            enc_loss.extend(self.train_encoder(trainloader, lr_enc, extra_encoder_training, [optimizer_encoder_1, optimizer_encoder_2]))
            np.savez(self.ckpt_path / "train_tracker_enc.npz", modality_loss=m_loss, shared_loss=shared_loss, 
                        encoder_loss=enc_loss, shared_mask=np.stack(shared_mask),
                        m1_mask= np.stack(modality_specific_masks[self.modality_names[0]]),
                        m2_mask= np.stack(modality_specific_masks[self.modality_names[1]])) 
            checkpoint = tf.train.Checkpoint(
                            encoders=self.encoders,
                            decoders=self.decoders,
                            shared_post_mean=self.shared_post_mean,
                            posterior_means=self.posterior_means,
                            shared_mask=self.shared_mask,
                            modality_masks=self.modality_masks
                        )
            
            checkpoint.write(str(self.ckpt_path / f"fusion_checkpoint_iter{iter_round}_extra_enc_training"))
        return dec_loss, enc_loss, shared_loss, m_loss


    
class LearnableMask(keras.layers.Layer):
    def __init__(self, input_dim, straight_through=True, init_mask_val=0, initial_temperature=1, final_temperature=0.2):
        super(LearnableMask, self).__init__()
        self.initial_temperature = initial_temperature
        self.mask_logits = tf.Variable(initial_value=tf.zeros(input_dim)+init_mask_val, trainable=True)
        self.temperature = initial_temperature
        self.straight_through = straight_through
        self.trainable = True
        self.final_temperature = final_temperature
        self.binary_mask = tf.round(self.gumbel_softmax(self.mask_logits))

    def mask_size(self):
        return tf.reduce_sum(self.binary_mask)

    def l1(self):
        mask = tf.sigmoid(self.mask_logits)
        return tf.reduce_sum(mask)

    def entropy(self):
        probabilities = tf.sigmoid(self.mask_logits)
        entropy = -tf.reduce_mean(probabilities * tf.math.log(probabilities + 1e-9)+(1-probabilities) * tf.math.log((1-probabilities) + 1e-9))
        return entropy

    def entropy_regularization(self):
        mask = tf.sigmoid(self.mask_logits)
        mask = tf.clip_by_value(mask, 1e-3, 1 - 1e-3) 
        entropy = -mask * tf.math.log(mask) - (1 - mask) * tf.math.log(1 - mask)
        entropy_loss = tf.reduce_mean(entropy)
        return entropy_loss
    
    def gumbel_softmax(self, logits, n_samples=0.2):
        probs = tf.sigmoid(logits)
        probs = tf.clip_by_value(probs, 1e-2, 1 - 1e-2) 
        distribution = tfp.distributions.RelaxedBernoulli(self.temperature, probs=probs, allow_nan_stats=False)
        sample = distribution.sample()
        return tf.clip_by_value(sample, 1e-6, 1.)
    
    def test(self):
        return self.gumbel_softmax(self.mask_logits)

    def call(self, x):
        if self.trainable is False:
            return self.binary_mask * x
        else:
            mask = self.gumbel_softmax(self.mask_logits)
            self.binary_mask = tf.round(mask)
            return x * mask  # Element-wise multiplication
 
    
def create_encoder_inputs(encoder, input_size) -> keras.Input:

        # Multiple inputs, e.g. BERT
        if isinstance(input_size, dict):

            # Map existing encoder inputs to their names
            encoder_inputs = {
                tensor.name.split(":")[0].split("/")[-1]: tensor
                for tensor in encoder.inputs
            }

            inputs = {}

            for name, shape in input_size.items():

                dtype = encoder_inputs[name].dtype

                inputs[name] = keras.Input(
                    shape=tuple(shape),
                    dtype=dtype,
                    name=name
                )

            return inputs

        # Single input, e.g. DINOv2
        else:
            return keras.Input(
                shape=tuple(input_size),
                dtype=encoder.inputs[0].dtype
            )



def convert_modality_input(data, modality):
    x = data[modality]

    with tf.device("/GPU:0"):
        return tf.nest.map_structure(tf.convert_to_tensor, x)






# def __init__(self,
#                  encoders,
#                  decoders,
#                  num_train_samples,
#                  z_sizes,
#                  shared_size,
#                  modality_names,
#                  modality_shapes,
#                  ckpt_path,
#                  gamma=1,
#                  mask=False,
#                  beta=1,
#                  representation_fns=None,
#                  mi_lr = 1e-4,
#                  mi_num_iter = 5,
#                  l1 = 0.1,
#                  l2 = 0.1):
#         super().__init__(encoders, decoders, num_train_samples, z_sizes, shared_size, modality_names, modality_shapes, ckpt_path, gamma, mask, beta, representation_fns)
        
#         self.mi_num_iter = mi_num_iter
#         self.l1 = l1 # amount of MI between shared und specific on the Loss function 
#         self.l2 = l2 # amount of MI between shared across modalities 
#         # self.estimator_name = estimator_name
#         # self.mi_estimators = eval(estimator_name)(self.sample_dim, self.sample_dim, self.hidden_size).cuda()
#         # self.mi_optimizer = torch.optim.Adam(self.mi_estimator.parameters(), lr = lr)

#         # Dictionaries for the specific-vs-shared estimators (CLUB)
#         self.mi_estimators = {}
#         self.mi_optimizers = {}

#         # 1. Shared MI estimator: maximizes MI between shared modalities -> uses InfoNCE
#         # Both inputs have dimension self.shared_size
#         shared_hidden_size = max(
#             64,
#             min(256, 2 * self.shared_size)
#         )

#         self.shared_mi_estimator = InfoNCE(
#             x_dim=self.shared_size,
#             y_dim=self.shared_size,
#             hidden_size=shared_hidden_size
#         )

#         self.shared_mi_optimizer = tf.keras.optimizers.Adam(learning_rate=mi_lr)

#         # 2. Modality-specific MI estimators: minimizes MI between specific (x) and shared (y) -> uses CLUB
#         for mod_name, z_size in self.z_sizes.items():
#             specific_dim = z_size
#             shared_dim = self.shared_size

#             hidden_size = max(
#                 64,
#                 min(256, 2 * max(shared_dim, specific_dim))
#             )

#             # Note: x_dim = specific_dim, y_dim = shared_dim to match estimator(z_m, z_s)
#             self.mi_estimators[mod_name] = CLUB(
#                 x_dim=specific_dim,
#                 y_dim=shared_dim,
#                 hidden_size=hidden_size
#             )

#             self.mi_optimizers[mod_name] = tf.keras.optimizers.Adam(learning_rate=mi_lr)


