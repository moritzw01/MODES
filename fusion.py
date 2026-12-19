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
from models import FastCachedEncoder
from data import DeMuReFusionConfig, DeMuReMIFusionConfig, TrainConfig, ModalityType


from torch.utils.data import DataLoader

from tqdm import tqdm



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
    def __init__(self, config: DeMuReFusionConfig, num_train_samples: int , num_val_samples: int = None):

        super(DeMuReFusion, self).__init__()

        self.fusion_config = config
        
        self.mask = config.mask
        self.z_sizes = config.z_sizes
        self.shared_size = config.shared_size


        self.n_train = num_train_samples
        self.n_val = num_val_samples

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

        # validation means 
        if self.n_val is not None: 
            self.val_posterior_means = {}
            for mod, z_size in self.z_sizes.items():
                self.val_posterior_means[mod] = tf.Variable(
                    tf.random.normal((self.n_val, z_size))
                )
    
            self.val_shared_post_mean = tf.Variable(
                tf.random.normal((self.n_val, self.shared_size)),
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
        self.encoders: dict[ModalityType, FastCachedEncoder] = {}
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
        encoder = FastCachedEncoder(
            backbone=backbone_model,
            heads=heads_model,
            train_num_samples=self.n_train,
            val_num_samples=self.n_val,
            emb_dim=representation.shape[1]
        )
        dummy_inputs = tf.nest.map_structure(
            lambda t: tf.zeros(
                (1, *(d if d is not None else 16 for d in t.shape[1:])), 
                dtype=t.dtype
            ),
            inputs
        )
        _ = encoder(inputs = dummy_inputs, training=False)
        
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
    
    def train(self,
              train_loader:DataLoader,
              val_loader: DataLoader,
              config: TrainConfig):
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


        # val optimizer 
        val_optimizer_1 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        val_optimizer_2 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        val_optimizer_3 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        val_optimizer_4 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        val_dec_loss, val_enc_loss, val_shared_loss, val_m_loss = [], [], [], []



        checkpoint = tf.train.Checkpoint(
                        encoders=self.encoders,
                        decoders=self.decoders,
                        shared_post_mean=self.shared_post_mean,
                        posterior_means=self.posterior_means,
                        shared_mask=self.shared_mask,
                        modality_masks=self.modality_masks
                    )
        # Run the first round without the masking
        if no_mask_epochs is not None and self.mask is True:
            self.mask = False
            start = time.perf_counter()
            print("modality latent...", flush=True)
            m_loss.extend(self.optimize_modality_latent(train_loader,
                                                        no_mask_epochs,
                                                        [optimizer_1,optimizer_2],
                                                        is_val=False))
            val_m_loss.extend(self.optimize_modality_latent(val_loader,
                                                            no_mask_epochs,
                                                            [val_optimizer_1, val_optimizer_2],
                                                            is_val=True))
            print(
                f"Modality optimization: {time.perf_counter() - start:.2f}s",
                flush=True
            )

            start = time.perf_counter()
            print("shared latent...", flush=True)
            shared_loss.extend(self.optimize_shared_latent(train_loader,
                                                           no_mask_epochs,
                                                           [optimizer_3,optimizer_4],
                                                           is_val=False))
            val_shared_loss.extend(self.optimize_shared_latent(val_loader,
                                                               no_mask_epochs,
                                                               [val_optimizer_3, val_optimizer_4],
                                                               is_val=True))
            print(
                f"Shared optimization: {time.perf_counter() - start:.2f}s",
                flush=True
            )
            start = time.perf_counter()
            print("Encoder...", flush=True)
            enc_loss.extend(self.train_encoder(train_loader,
                                               no_mask_epochs,
                                               [optimizer_encoder_1, optimizer_encoder_2],
                                               is_val=False))
            val_enc_loss.extend(self.train_encoder(val_loader,
                                                   no_mask_epochs,
                                                   [],
                                                   is_val=True))
            print(
                f"Encoder training: {time.perf_counter() - start:.2f}s",
                flush=True
            )
            
            optimizer_1 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            optimizer_2 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            optimizer_3 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            optimizer_4 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            self.mask = True
        
        for iter_round in tqdm(range(iteration_count)):
            m_loss.extend(self.optimize_modality_latent(train_loader,
                                                        epochs_dec,
                                                        [optimizer_1,optimizer_2],
                                                        is_val=False))
            val_m_loss.extend(self.optimize_modality_latent(val_loader,
                                                            epochs_dec,
                                                            [val_optimizer_1, val_optimizer_2],
                                                            is_val=True))
            shared_loss.extend(self.optimize_shared_latent(train_loader,
                                                           epochs_dec,
                                                           [optimizer_3,optimizer_4],
                                                           is_val=False))
            val_shared_loss.extend(self.optimize_shared_latent(val_loader,
                                                               epochs_dec,
                                                               [val_optimizer_3, val_optimizer_4],
                                                               is_val=True))
            enc_loss.extend(self.train_encoder(train_loader,
                                               epochs_enc,
                                               [optimizer_encoder_1, optimizer_encoder_2],
                                               is_val=False))
            val_enc_loss.extend(self.train_encoder(val_loader,
                                                   no_mask_epochs,
                                                   [],
                                                   is_val=True))

            # Annealing and recording temperature
            for modality_name, z_size in self.z_sizes.items():
                self._anneal_temperature(modality_name=modality_name, annealing_strategy=temp_annealing, iter_round=iter_round, n_rounds=iteration_count)
                modality_specific_masks[modality_name].append(self.modality_masks[modality_name].binary_mask.numpy())
            self._anneal_temperature(modality_name='shared', annealing_strategy=temp_annealing, iter_round=iter_round, n_rounds=iteration_count)           
            shared_mask.append(self.shared_mask.binary_mask.numpy()) 
            #tf.keras.backend.clear_session()
            #gc.collect() 
            # Prepare the data as a dictionary or list of lists
            np.savez(self.ckpt_path / "train_tracker.npz",
                     modality_loss=m_loss,
                     shared_loss=shared_loss,
                     encoder_loss=enc_loss,
                     shared_mask=np.stack(shared_mask),
                     val_modality_loss= val_m_loss,
                     val_shared_loss = val_shared_loss,
                     val_enc_loss = val_enc_loss,
                     m1_mask= np.stack(modality_specific_masks[self.modality_names[0]]),
                     m2_mask= np.stack(modality_specific_masks[self.modality_names[1]])
                     )
            if iter_round >50: 
                if iter_round%20 == 0: 
                    checkpoint.write(str(self.ckpt_path / f"fusion_checkpoint_iter{iter_round}"))

        if extra_encoder_training is not None:
            enc_loss.extend(self.train_encoder(train_loader,
                                               extra_encoder_training,
                                               [optimizer_encoder_1, optimizer_encoder_2],
                                               is_val=False))
            val_enc_loss.extend(self.train_encoder(val_loader,
                                                   extra_encoder_training,
                                                   [],
                                                   is_val=True))
            np.savez(self.ckpt_path / "train_tracker.npz",
                                 modality_loss=m_loss,
                                 shared_loss=shared_loss,
                                 encoder_loss=enc_loss,
                                 shared_mask=np.stack(shared_mask),
                                 val_modality_loss= val_m_loss,
                                 val_shared_loss = val_shared_loss,
                                 val_enc_loss = val_enc_loss,
                                 m1_mask= np.stack(modality_specific_masks[self.modality_names[0]]),
                                 m2_mask= np.stack(modality_specific_masks[self.modality_names[1]])
                                 ) 
            checkpoint.write(str(self.ckpt_path / f"fusion_checkpoint_iter{iter_round}_extra_enc_training"))

        return dec_loss, enc_loss, shared_loss, m_loss, val_dec_loss, val_enc_loss, val_shared_loss, val_m_loss


    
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

    

    def optimize_modality_latent(self,
                                 trainloader: DataLoader,
                                 n_epochs: int,
                                 optimizers,
                                 is_val: bool
                                 ):

        latents_dict = self.val_posterior_means if is_val else self.posterior_means
        
        loss_fn = tf.keras.losses.MeanSquaredError()
        loss_trend = []  
        if self.mask:
            for modality_name in self.modality_names:
                self.modality_masks[modality_name].trainable = False
            
            self.shared_mask.trainable = (not is_val)
        
        for epoch in range(n_epochs):
            batch_ind = 0
            epoch_loss_sum = 0 
            num_batches = 0
            for data in trainloader:
                
                batch_loss = 0
                batch_ids = data["id"]
                for m_ind, (mod, z) in enumerate(latents_dict.items()):
                    # calling the encoders with ids for caching 
                    # in case every item is cached after the first run the flag skip_raw_data from the 
                    # dataset is set to true and just the ids are returned from the dataloader 
                    prev_modality = self.modality_names[m_ind-1 if m_ind>0 else self.n_modalitites-1]

                    if trainloader.dataset.skip_raw_data: 
                        target_representation = self.encoders[mod].get_cached_representation(batch_ids, is_val)
                        _, z_s_other, _ = self.encoders[prev_modality](idx=batch_ids, is_val= is_val)
                    else: 
                        x_m = convert_modality_input(data, mod)
                        _, _, target_representation = self.encoders[mod](x_m, idx=batch_ids, training=False, is_val = is_val)
    
                        prev_input = convert_modality_input(data, prev_modality)
                        _, z_s_other, _ = self.encoders[prev_modality](prev_input, idx = batch_ids, training=False, is_val= is_val)
                    
                    with tf.GradientTape() as tape:
                        loss = 0
                        trainable_var = []
                        if (not is_val) and self.mask:
                            trainable_var.append(self.shared_mask.mask_logits)
                        
                        # draw from the distribution by adding noise 

                        batch_size = target_representation.shape[0]
                        # reparameterization trick just during training 
                        if not is_val: 
                            noise_m = tf.random.normal(shape=(batch_size ,self.z_sizes[mod]), mean=0.0, stddev=0.1)
                            noise_s = tf.random.normal(shape=(batch_size ,self.shared_size), mean=0.0, stddev=0.1)
                        else: 
                            noise_m = tf.random.normal(shape=(batch_size ,self.z_sizes[mod]), mean=0.0, stddev=0)
                            noise_s = tf.random.normal(shape=(batch_size ,self.shared_size), mean=0.0, stddev=0)

                        z_s_other = z_s_other+noise_s
                        z_m = z[batch_ind:batch_ind+batch_size]+noise_m
                        mse = latents_dict[mod][batch_ind:batch_ind+batch_size]**2
                        if self.mask:
                            loss += (0.1*self.beta*(self.shared_mask.l1())+self.gamma*(self.shared_mask.entropy_regularization())) 
                            z_s_other = self.shared_mask(z_s_other)
                            z_m = self.modality_masks[mod](z_m)
                        reconst = self.decoders[mod](tf.concat([z_m, z_s_other], -1), training= (not is_val))
                        # loss for embedding is using the calculated target before
                        loss += loss_fn(target_representation, reconst)

                        loss += 0.01*tf.reduce_mean(mse)
                        trainable_var.append(latents_dict[mod])
                        if not is_val: 
                            trainable_var.extend(self.decoders[mod].trainable_variables)
                        
                    gradients = tape.gradient(loss, trainable_var)
                    optimizers[m_ind].apply_gradients(zip(gradients, trainable_var))
                    batch_loss += loss
                    
                    del tape
                epoch_loss_sum += batch_loss
                num_batches += 1
                batch_ind += batch_size     
                
            loss_trend.append( (epoch_loss_sum/num_batches).numpy())

        if not np.isnan(loss.numpy()) and (not is_val):
            if self.mask: 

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
    
    def optimize_shared_latent(self,
                               trainloader: DataLoader,
                               n_epochs,
                               optimizers,
                               is_val: bool = False):
        latents_dict_posterior_means = self.val_posterior_means if is_val else self.posterior_means
        latents_dict_shared_mean = self.val_shared_post_mean if is_val else self.shared_post_mean

        loss_fn = tf.keras.losses.MeanSquaredError()
        loss_trend = []
        if self.mask:
            for modality_name in self.modality_names:
                self.modality_masks[modality_name].trainable = True
            self.shared_mask.trainable = False
        for epoch in range(n_epochs):
            batch_ind = 0
            epoch_loss = []
            epoch_loss_sum = 0
            num_batches = 0
            for data in trainloader:
                
                batch_loss = 0
                batch_ids = data["id"]
                for m_ind, (mod, z) in enumerate(latents_dict_posterior_means.items()):
                    
                    if trainloader.dataset.skip_raw_data:
                        target_representation = self.encoders[mod].get_cached_representation(batch_ids, is_val=is_val)
                    else: 
                        x_m = convert_modality_input(data, mod)
                        _, _, target_representation = self.encoders[mod](x_m, idx=batch_ids, training=False, is_val= is_val)

                    with tf.GradientTape() as tape:
                        trainable_var = [latents_dict_shared_mean]
                        batch_size = target_representation.shape[0]
                        mse = latents_dict_shared_mean[batch_ind:batch_ind+batch_size]**2 

                        if not is_val: 
                            noise_m = tf.random.normal(shape=(batch_size ,self.z_sizes[mod]), mean=0.0, stddev=0.1)
                            noise_s = tf.random.normal(shape=(batch_size ,self.shared_size), mean=0.0, stddev=0.1)
                        else: 
                            noise_m = tf.random.normal(shape=(batch_size ,self.z_sizes[mod]), mean=0.0, stddev=0)
                            noise_s = tf.random.normal(shape=(batch_size ,self.shared_size), mean=0.0, stddev=0)

                        z_m = z[batch_ind:batch_ind+batch_size]+noise_m
                        z_s = latents_dict_shared_mean[batch_ind:batch_ind+batch_size]+noise_s
                        if self.mask:
                            z_m = self.modality_masks[mod](z_m)
                            z_s = self.shared_mask(z_s)
                        loss = 0.01*tf.reduce_mean(mse)

                        reconst = self.decoders[mod](tf.concat([z_m, z_s], -1), training=(not is_val))
                        loss += loss_fn(target_representation,reconst)
                        # loss += 0.01*self._frobenius_distance_cosine(z_m, z_s)
                        if not is_val: 
                            trainable_var.extend(self.decoders[mod].trainable_variables)

                        if self.mask:
                            if not is_val: 
                                trainable_var.extend([self.modality_masks[mod].mask_logits])
                            loss += self.beta*(self.modality_masks[mod].l1()) + (self.gamma*self.modality_masks[mod].entropy_regularization())
                    gradients = tape.gradient(loss, trainable_var)
                    optimizers[m_ind].apply_gradients(zip(gradients, trainable_var))
                    batch_loss += loss
                    del tape 
                batch_ind += batch_size 
                epoch_loss.append(batch_loss) 
                epoch_loss_sum += batch_loss
                num_batches += 1
            loss_trend.append( (epoch_loss_sum/num_batches).numpy()) 
        if not np.isnan(loss.numpy()) and (not is_val):
            for mod, zm in self.posterior_means.items():
                self.decoders[mod].save_weights(
                    self.ckpt_path / f"{mod}_decoder.weights.h5"
                )
                if self.mask: 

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
    
    def train_encoder(self,
                      trainloader: DataLoader,
                      n_epochs,
                      optimizers,
                      is_val: bool):
        loss_trend = []
        self._set_trainable_mask(trainable=False)

        latents_dict_posterior_means = self.val_posterior_means if is_val else self.posterior_means
        latents_dict_shared_mean = self.val_shared_post_mean if is_val else self.shared_post_mean
        
        for epoch in range(n_epochs):
            batch_ind = 0
            epoch_loss_sum = 0
            num_batches = 0
            for data in trainloader:
                batch_loss = 0
                batch_ids = data["id"]
                for m_ind, (mod, encoder) in  enumerate(self.encoders.items()):

                    # caching inside the encoder and getting the representation from the backbone
                    # to feed it into the heads inside the taped gradient to not store the backbone for backprop 
                    # results in faster training with higher batchsize  

                    # the skip_raw_data flag is activated if every datapoint is cached --> dataloader only returns ids 
                    if trainloader.dataset.skip_raw_data: 
                        rep = encoder.get_cached_representation(batch_ids, is_val=is_val)
                    else: 
                        x_m = convert_modality_input(data, mod)
                        rep = encoder.get_representation(x_m, idx=batch_ids, is_val=is_val)
                    batch_size = rep.shape[0]
                    

                    if is_val: 
                        z_m, z_s, _ = encoder(representation = rep, is_val= is_val, training= (not is_val))
                        shared_mse = (latents_dict_shared_mean[batch_ind:batch_ind+batch_size] - z_s)**2
                        mod_mse = (latents_dict_posterior_means[mod][batch_ind:batch_ind+batch_size]-z_m)**2
                        shared_loss = tf.reduce_sum(self.shared_mask(shared_mse), -1)/tf.reduce_sum(self.shared_mask.binary_mask)
                        modality_loss = tf.reduce_sum(self.modality_masks[mod](mod_mse), -1)/tf.reduce_sum(self.modality_masks[mod].binary_mask)
                        loss = 10*tf.reduce_mean(shared_loss) + tf.reduce_mean(modality_loss)
                    else: 
                        with tf.GradientTape() as tape:
                            z_m, z_s, _ = encoder(representation = rep, is_val= is_val, training= (not is_val))
                            shared_mse = (latents_dict_shared_mean[batch_ind:batch_ind+batch_size] - z_s)**2
                            mod_mse = (latents_dict_posterior_means[mod][batch_ind:batch_ind+batch_size]-z_m)**2
                            shared_loss = tf.reduce_sum(self.shared_mask(shared_mse), -1)/tf.reduce_sum(self.shared_mask.binary_mask)
                            modality_loss = tf.reduce_sum(self.modality_masks[mod](mod_mse), -1)/tf.reduce_sum(self.modality_masks[mod].binary_mask)
                            loss = 10*tf.reduce_mean(shared_loss) + tf.reduce_mean(modality_loss)
                            trainable_var = encoder.trainable_variables
                        gradients = tape.gradient(loss, trainable_var)
                        optimizers[m_ind].apply_gradients(zip(gradients, trainable_var))
                        del tape
                    
                    batch_loss += loss

                batch_ind += batch_size 
                epoch_loss_sum += batch_loss
                num_batches += 1
            loss_trend.append( (epoch_loss_sum/num_batches).numpy())
        if not np.isnan(loss.numpy()) and (not is_val):
            for (mod, encoder) in self.encoders.items():
                encoder.save_weights(self.ckpt_path / f"{mod}_encoder.weights.h5")
        return loss_trend

    def lock_encoders(self): 
        for _, encoder in self.encoders.items():
            encoder.lock = True

    def get_encoder_outputs(self, dataloader: DataLoader, is_val: bool = False):
        outputs = {
            mod: {}
            for mod in self.modality_names
        }
        for data in tqdm(dataloader):
            idx = data["id"]
            for mod, encoder in self.encoders.items():
                if dataloader.dataset.skip_raw_data:
                    if encoder.lock:
                        raise ValueError(
                            f"Encoder '{mod}' ist gelockt, aber skip_raw_data=True liefert keine"
                            " Rohdaten."
                        )
                    
                    rep = encoder.get_cached_representation(idx, is_val=is_val)
                else:
                    x_m = convert_modality_input(data, mod)
                    rep = encoder.get_representation(x_m, idx=idx, is_val=is_val)
                if dataloader.dataset.skip_raw_data: 
                    rep = encoder.get_cached_representation(idx, is_val=is_val)
                else: 
                    x_m = convert_modality_input(data, mod)
                    rep = encoder.get_representation(x_m, idx=idx, is_val=is_val)
                
                # x_m = convert_modality_input(data, mod)
                z_m, z_s, _ = encoder(representation=rep, training=False)
                z_m_masked = (self.modality_masks[mod].binary_mask * z_m).numpy()
                z_s_masked = (self.shared_mask.binary_mask * z_s).numpy()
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

    def clear_encoder_caches(self, is_val):
        for encoder in self.encoders.values():
            if hasattr(encoder, "clear_cache"):
                encoder.clear_cache(is_val)

    def warmup_caches(self, warmup_loader, save_path: Path, load_path: Path = None, is_val: bool = False) -> bool:
        if load_path is not None:
            return self.load_warmup_caches(load_path, is_val)

        print("Fülle VRAM-Caches einmalig...", flush=True)
        for data in tqdm(warmup_loader, desc="Warming up"):
            batch_ids = data["id"]

            for mod in self.modality_names:
                x_m = convert_modality_input(data, mod)
                self.encoders[mod].get_representation(
                    x_m,
                    idx=batch_ids,
                    is_val= is_val
                )

        # Optional: Große Backbones (DINOv2, BERT) komplett aus dem VRAM löschen!
        save_path_base = save_path
        for mod in self.modality_names:
            if is_val: 
                save_path = save_path_base / f"val_cache_{mod}.pkl"
            else: 
                save_path = save_path_base / f"cache_{mod}.pkl"
            self.encoders[mod].save_cache(
                save_path,
                is_val
            )

        return all(encoder.is_fully_cached(is_val) for _, encoder in self.encoders.items())

    def load_warmup_caches(self, load_path: Path, is_val: bool = False):
        load_path_base = load_path

        for mod in self.modality_names:
            if is_val: 
                load_path = load_path_base / f"val_cache_{mod}.pkl"
            else: 
                load_path = load_path_base / f"cache_{mod}.pkl"
            self.encoders[mod].load_cache(
                load_path,
                is_val
            )
        return all(encoder.is_fully_cached(is_val) for _, encoder in self.encoders.items())



from fvcore.common.param_scheduler import LinearParamScheduler, ConstantParamScheduler, CompositeParamScheduler
from data import TrainConfig, DeMuReMIFusionConfig

class BetaWarmUpScheduler():
    """
    Class that schedules the amount of Mutual Information throughout the training
    since later iterations have a more stable MI estimation. 
    The scheduler schedules linear along the outer iterations with an optional burn in 
    to give the estimators time to converge 
    
    """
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


    def schedule_l1(self, current_outer_iter): 
        return self.scheduler_l1(self.where(current_outer_iter))

    def schedule_l2(self, current_outer_iter): 
        return self.scheduler_l2(self.where(current_outer_iter))

    def where(self, current_outer_iter: int) -> float:
        """
        current_epcoh is expected to be the number of total epochs over all the optimization stages. 
        """
        if current_outer_iter <= self.iterations: 
            return float(current_outer_iter/ (self.iterations-1))
        else: 
            raise ValueError(
                "outer iter > total iterations or division by zero"
            )

            
    
class DeMuReFusionMI(DeMuReFusion): 
    """
    implements a Mutual Information Loss function for the recreation error 
    with a CLUB and InfoNCE based Mutual Information estimation based on the batch size. 
    The Loss function is described as following: 
    L = L_recreation + l_1 * MI(Z_shared ; Z_specific) - l_2 * MI(Z_mod1 ; Z_mod2)
    The first additional Term is minimizing MI between the shared and specific Information in the same modality. 
    The second term maximizes MI cross modality between the shared modalities.  
    """
    def __init__(self, config: DeMuReMIFusionConfig, num_train_samples, num_val_samples):
    
        super().__init__(config, num_train_samples, num_val_samples)
        

        self.mi_num_iter = config.mi_num_iter
        self.mi_lr = config.mi_lr
        self.l1 = config.l1 # amount of MI between shared und specific on the Loss function 
        self.l2 = config.l2 

        # Dictionaries for the specific-vs-shared estimators (CLUB)
        self.mi_estimators: dict[ModalityType, CLUB] = {}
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
                                 trainloader: DataLoader,
                                 n_epochs: int,
                                 current_iter: int,
                                 optimizers: list,
                                 l1_scheduler: BetaWarmUpScheduler,
                                 is_val: bool = False):

        latents_dict = self.val_posterior_means if is_val else self.posterior_means

        loss_fn = tf.keras.losses.MeanSquaredError()
        loss_trend = []  
        mi_loss = []
        if self.mask:
            for modality_name in self.modality_names:
                self.modality_masks[modality_name].trainable = False
            
            self.shared_mask.trainable = (not is_val)

        for epoch in range(n_epochs):
            batch_ind = 0
            num_batches = 0
            epoch_loss_sum = 0 
            for data in trainloader:
                batch_loss = 0
                batch_ids = data["id"]
                for m_ind, (mod, z) in enumerate(latents_dict.items()):
                    mutual_info_est = 0 
                    # calling the encoders with ids for caching 
                    prev_modality = self.modality_names[m_ind-1 if m_ind>0 else self.n_modalitites-1]
                    
                    if trainloader.dataset.skip_raw_data: 
                        target_representation = self.encoders[mod].get_cached_representation(batch_ids, is_val)
                        _, z_s_other, _ = self.encoders[prev_modality](idx=batch_ids, is_val= is_val)
                    else: 
                        x_m = convert_modality_input(data, mod)
                        _, _, target_representation = self.encoders[mod](x_m, idx=batch_ids, training=False, is_val = is_val)
    
                        prev_input = convert_modality_input(data, prev_modality)
                        _, z_s_other, _ = self.encoders[prev_modality](prev_input, idx = batch_ids, training=False, is_val= is_val)
                    
                    with tf.GradientTape() as tape:
                        loss = 0
                        trainable_var = []

                        if (not is_val) and self.mask:
                            trainable_var.append(self.shared_mask.mask_logits)
                        
                        

                        batch_size = target_representation.shape[0]
                        # draw from the distribution by adding noise 
                        # reparameterization trick just during training 
                        if not is_val: 
                            noise_m = tf.random.normal(shape=(batch_size ,self.z_sizes[mod]), mean=0.0, stddev=0.1)
                            noise_s = tf.random.normal(shape=(batch_size ,self.shared_size), mean=0.0, stddev=0.1)
                        else: 
                            noise_m = tf.random.normal(shape=(batch_size ,self.z_sizes[mod]), mean=0.0, stddev=0)
                            noise_s = tf.random.normal(shape=(batch_size ,self.shared_size), mean=0.0, stddev=0)

                        z_s_other = z_s_other+noise_s
                        z_m = z[batch_ind:batch_ind+batch_size]+noise_m
                        mse = latents_dict[mod][batch_ind:batch_ind+batch_size]**2
                        if self.mask:
                            loss += (0.1*self.beta*(self.shared_mask.l1())+self.gamma*(self.shared_mask.entropy_regularization())) 
                            z_s_other = self.shared_mask(z_s_other)
                            z_m = self.modality_masks[mod](z_m)
                        reconst = self.decoders[mod](tf.concat([z_m, z_s_other], -1), training = (not is_val))


                        # MI estimation for every modality = mean posterior_m 
                        if l1_scheduler.where(current_iter) < l1_scheduler.burn_duration:
                            mutual_info_est = 0 
                        else: 
                            mutual_info_est = self.mi_estimators[mod](z_m, z_s_other, training=False)
                        
                        
                        # loss for embedding is using the calculated target before
                        loss += loss_fn(target_representation, reconst)

                        loss += 0.01*tf.reduce_mean(mse)

                        # extended loss 

                        loss += l1_scheduler.schedule_l1(current_iter) * (mutual_info_est/self.n_modalitites)


                        trainable_var.extend([latents_dict[mod]])
                        if not is_val:
                            trainable_var.extend(self.decoders[mod].trainable_variables)

                    gradients = tape.gradient(loss, trainable_var)
                    optimizers[m_ind].apply_gradients(zip(gradients, trainable_var))
                    batch_loss += loss
                    del tape

                    # MI estimator retrain to fit to changed latent space 
                    # club estimates latent due to conditional propbability 
                    # --> direction of inputs is relevant 
                    # want to est MI based on model p(specific | shared) of the updated MI upper bound 
                    if not is_val: 
                        z_m_updated = latents_dict[mod][batch_ind:batch_ind+batch_size] + noise_m
                        mi_loss.append(self.train_CLUB(mod, z_m_updated, z_s_other))

                epoch_loss_sum += batch_loss
                num_batches += 1
                batch_ind += batch_size     
            loss_trend.append( (epoch_loss_sum/num_batches).numpy())      
        if not np.isnan(loss.numpy()) and (not is_val):
            if self.mask: 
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
        return loss_trend, mi_loss


    def train_encoder(self,
                      trainloader,
                      n_epochs,
                      current_iter: int,
                      optimizers: list,
                      l2_scheduler: BetaWarmUpScheduler,
                      is_val: bool = False
                      ):

            latents_dict_posterior_means = self.val_posterior_means if is_val else self.posterior_means
            latents_dict_shared_mean = self.val_shared_post_mean if is_val else self.shared_post_mean
                    

            loss_trend = []
            mi_loss = []
            self._set_trainable_mask(trainable=False)
            for epoch in range(n_epochs):
                batch_ind = 0
                epoch_loss_sum = 0
                num_batches = 0
                for data in trainloader:
                    batch_loss = 0
                    batch_ids = data["id"]
                    for m_ind, (mod, encoder) in  enumerate(self.encoders.items()):
                        # get other shared rep for MI estimation between shared reps
                        prev_modality = self.modality_names[m_ind-1 if m_ind>0 else self.n_modalitites-1]
                        if trainloader.dataset.skip_raw_data: 
                            rep = encoder.get_cached_representation(batch_ids, is_val=is_val)
                            prev_rep = self.encoders[prev_modality].get_cached_representation(batch_ids, is_val=is_val)
                            _, z_s_other, _ = self.encoders[prev_modality](representation = prev_rep, training= (not is_val), is_val = is_val)
                        else: 
                            x_m = convert_modality_input(data, mod)
                            rep = encoder.get_representation(x_m, idx=batch_ids,is_val=is_val)
                            prev_input = convert_modality_input(data, prev_modality)
                            prev_rep = self.encoders[prev_modality].get_representation(inputs = prev_input,idx = batch_ids, is_val=is_val)
                            _, z_s_other, _ = self.encoders[prev_modality](representation = prev_rep, idx = batch_ids, training= (not is_val), is_val=is_val)
                        
                        # caching inside the encoder and getting the representation from the backbone
                        # to feed it into the heads inside the taped gradient to not store the backbone for backprop 
                        batch_size = rep.shape[0]
                        if is_val: 
                            z_m, z_s, _ = encoder(representation = rep, is_val= is_val, training= (not is_val))
                            shared_mse = (latents_dict_shared_mean[batch_ind:batch_ind+batch_size] - z_s)**2
                            mod_mse = (latents_dict_posterior_means[mod][batch_ind:batch_ind+batch_size]-z_m)**2
                            shared_loss = tf.reduce_sum(self.shared_mask(shared_mse), -1)/tf.reduce_sum(self.shared_mask.binary_mask)
                            modality_loss = tf.reduce_sum(self.modality_masks[mod](mod_mse), -1)/tf.reduce_sum(self.modality_masks[mod].binary_mask)
                            loss = 10*tf.reduce_mean(shared_loss) + tf.reduce_mean(modality_loss)
                            loss -= self.get_shared_MI_est(
                                        z_s,
                                        z_s_other,
                                        current_iter,
                                        epoch,
                                        l2_scheduler
                                        )
        
                        else: 
                            with tf.GradientTape() as tape:
                                z_m, z_s, _ = encoder(representation = rep, is_val= is_val, training= (not is_val))
                                shared_mse = (latents_dict_shared_mean[batch_ind:batch_ind+batch_size] - z_s)**2
                                mod_mse = (latents_dict_posterior_means[mod][batch_ind:batch_ind+batch_size]-z_m)**2
                                shared_loss = tf.reduce_sum(self.shared_mask(shared_mse), -1)/tf.reduce_sum(self.shared_mask.binary_mask)
                                modality_loss = tf.reduce_sum(self.modality_masks[mod](mod_mse), -1)/tf.reduce_sum(self.modality_masks[mod].binary_mask)
                                loss = 10*tf.reduce_mean(shared_loss) + tf.reduce_mean(modality_loss)
                                loss -= self.get_shared_MI_est(
                                            z_s,
                                            z_s_other,
                                            current_iter,
                                            epoch,
                                            l2_scheduler
                                            )
            
                                trainable_var = encoder.trainable_variables
                            gradients = tape.gradient(loss, trainable_var)
                            optimizers[m_ind].apply_gradients(zip(gradients, trainable_var))
                            del tape

                            _, z_s_updated, _ = encoder(representation=rep, training=False, is_val=is_val)    
                            z_s_updated_masked = self.shared_mask(z_s_updated) if self.mask else z_s_updated
                            z_s_other_masked = self.shared_mask(z_s_other) if self.mask else z_s_other

                            # retrain InfoNCE estimator on the new z_s 
                            mi_loss.append(self.train_InfoNCE(z_s_updated_masked, z_s_other_masked))
                        
                        batch_loss += loss

                    batch_ind += batch_size 
                    epoch_loss_sum += batch_loss
                    num_batches += 1
                loss_trend.append( (epoch_loss_sum/num_batches).numpy())

            if not np.isnan(loss.numpy()) and (not is_val):
                for (mod, encoder) in self.encoders.items():
                    encoder.save_weights(self.ckpt_path / f"{mod}_encoder.weights.h5")
            return loss_trend, mi_loss

    def get_shared_MI_est(
            self,
            z_s,
            z_s_other,
            current_iter,
            epoch,
            l2_scheduler: BetaWarmUpScheduler
            ): 
        # MI estimation, lower bound for MI maximization with InfoNCE estimator 
        
        z_s_masked = self.shared_mask(z_s) if self.mask else z_s
        z_s_other_masked = self.shared_mask(z_s_other) if self.mask else z_s_other

        # skip forward pass through estimator during burn rate 
        if l2_scheduler.where(current_iter) < l2_scheduler.burn_duration:
            cross_modal_mi_est = 0
        else:
            cross_modal_mi_est = self.shared_mi_estimator(z_s_masked, z_s_other_masked, training=False)
        
        return l2_scheduler.schedule_l2(current_iter) * (cross_modal_mi_est / self.n_modalitites)



    def train_CLUB(self, mod, x_samples, y_samples):
        # Detach inputs so gradients only update the CLUB estimator, not the encoders/latents
        x_detached = tf.stop_gradient(x_samples)
        y_detached = tf.stop_gradient(y_samples)
        loss = []
        for j in range(self.mi_num_iter):  # e.g., 5 iterations
            with tf.GradientTape() as tape:
                mi_loss = self.mi_estimators[mod].learning_loss(x_detached, y_detached)
                loss.append(mi_loss)
            
            gradients = tape.gradient(mi_loss, self.mi_estimators[mod].trainable_variables)
            self.mi_optimizers[mod].apply_gradients(
                zip(gradients, self.mi_estimators[mod].trainable_variables)
            )
        return loss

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


    def train(self,
              trainloader: DataLoader,
              valloader: DataLoader,
              config: TrainConfig):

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
        club_loss, infonce_loss = [], []
        shared_mask = []
        modality_specific_masks = {mod: [] for mod in self.modality_names}
        optimizer_1 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        optimizer_2 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        optimizer_3 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        optimizer_4 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        optimizer_encoder_1 = tf.keras.optimizers.Adam(learning_rate=lr_enc, clipvalue=1)
        optimizer_encoder_2 = tf.keras.optimizers.Adam(learning_rate=lr_enc, clipvalue=1)

        # val optimizer 
        val_optimizer_1 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        val_optimizer_2 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        val_optimizer_3 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        val_optimizer_4 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
        val_dec_loss, val_enc_loss, val_shared_loss, val_m_loss = [], [], [], []

        checkpoint = tf.train.Checkpoint(
                        encoders=self.encoders,
                        decoders=self.decoders,
                        shared_post_mean=self.shared_post_mean,
                        posterior_means=self.posterior_means,
                        shared_mask=self.shared_mask,
                        modality_masks=self.modality_masks,
                        mi_estimator=self.mi_estimators,
                        shared_mi_estimator= self.shared_mi_estimator
                    )

        # Run the first round without the masking
        if no_mask_epochs is not None and self.mask is True:
            self.mask = False
            print("modality latent...", flush=True)
            m, c = self.optimize_modality_latent(
                trainloader,
                no_mask_epochs,
                0,
                [optimizer_1,optimizer_2],
                scheduler
                )
            m_loss.extend(m)
            club_loss.extend(c)
            print("shared latent...", flush=True)
            shared_loss.extend(self.optimize_shared_latent(trainloader, no_mask_epochs, [optimizer_3,optimizer_4]))
            print("Encoder...", flush=True)
            enc, i = self.train_encoder(
                trainloader,
                no_mask_epochs,
                0,
                [optimizer_encoder_1, optimizer_encoder_2],
                scheduler
                )
            enc_loss.extend(enc)
            infonce_loss.extend(i)
            optimizer_1 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            optimizer_2 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            optimizer_3 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            optimizer_4 = tf.keras.optimizers.Adam(learning_rate=lr_dec, clipvalue=1)
            self.mask = True

        for iter_round in range(iteration_count):
            start = time.perf_counter()
            print("Starting modality optimization...", flush=True)
            m, c = self.optimize_modality_latent(
                trainloader,
                epochs_dec,
                iter_round,
                [optimizer_1,optimizer_2],
                scheduler,
                is_val=False
                )
            
            m_loss.extend(m)
            club_loss.extend(c)
            m_v, _ = self.optimize_modality_latent(
                valloader,
                epochs_dec,
                iter_round,
                [val_optimizer_1, val_optimizer_2],
                scheduler,
                is_val=True
                )
            val_m_loss.extend(m_v)
            print(
                f"Modality optimization: {time.perf_counter() - start:.2f}s",
                flush=True
            )

            start = time.perf_counter()
            print("Starting shared optimization...", flush=True)
            shared_loss.extend(self.optimize_shared_latent(
                trainloader,
                epochs_dec,
                [optimizer_3,optimizer_4],
                is_val=False)
                )
            
            val_shared_loss.extend(self.optimize_shared_latent(
                valloader,
                epochs_dec,
                [val_optimizer_3,val_optimizer_4],
                is_val=True)
                )
            print(
                f"Shared optimization: {time.perf_counter() - start:.2f}s",
                flush=True
            )
            start = time.perf_counter()
            print("Starting encoder training...", flush=True)
            enc, i = self.train_encoder(
                trainloader,
                epochs_enc,
                iter_round,
                [optimizer_encoder_1,optimizer_encoder_2],
                scheduler,
                is_val= False
                )
            enc_loss.extend(enc)
            infonce_loss.extend(i)
            enc_v, _ =  self.train_encoder(
                valloader,
                epochs_enc,
                iter_round,
                [optimizer_encoder_1,optimizer_encoder_2],
                scheduler,
                is_val= True
                )
            val_enc_loss.extend(enc_v)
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

            # Prepare the data as a dictionary or list of lists
            np.savez(self.ckpt_path / "train_tracker.npz",
                                 modality_loss=m_loss,
                                 shared_loss=shared_loss,
                                 encoder_loss=enc_loss,
                                 shared_mask=np.stack(shared_mask),
                                 val_modality_loss= val_m_loss,
                                 val_shared_loss = val_shared_loss,
                                 val_enc_loss = val_enc_loss,
                                 club_loss=club_loss,
                                 infonce_loss= infonce_loss,
                                 m1_mask= np.stack(modality_specific_masks[self.modality_names[0]]),
                                 m2_mask= np.stack(modality_specific_masks[self.modality_names[1]])
                                 )

            if iter_round >50: 
                if iter_round%20 == 0: 
                    checkpoint.write(str(self.ckpt_path / f"fusion_checkpoint_iter{iter_round}"))

        if extra_encoder_training is not None:
            enc, i = self.train_encoder(
                trainloader,
                extra_encoder_training,
                [optimizer_encoder_1, optimizer_encoder_2],
                is_val=False)
            enc_v, _ = self.train_encoder(
                valloader,
                extra_encoder_training,
                [optimizer_encoder_1, optimizer_encoder_2],
                is_val=True)
            enc_loss.extend(enc_v)
            np.savez(self.ckpt_path / "train_tracker.npz",
                        modality_loss=m_loss,
                        shared_loss=shared_loss,
                        encoder_loss=enc_loss,
                        shared_mask=np.stack(shared_mask),
                        val_modality_loss= val_m_loss,
                        val_shared_loss = val_shared_loss,
                        val_enc_loss = val_enc_loss,
                        club_loss=club_loss,
                        infonce_loss= infonce_loss,
                        m1_mask= np.stack(modality_specific_masks[self.modality_names[0]]),
                        m2_mask= np.stack(modality_specific_masks[self.modality_names[1]])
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


def build_model(
        config: DeMuReFusionConfig,
        num_train_samples: int,
        num_val_samples: int
        ) -> DeMuReFusion:

    if isinstance(config, DeMuReMIFusionConfig):
        return DeMuReFusionMI(config, num_train_samples, num_val_samples)

    elif isinstance(config, DeMuReFusionConfig):
        return DeMuReFusion(config, num_train_samples, num_val_samples)

    else:
        raise TypeError(
            f"Unsupported config type: {type(config).__name__}"
        ) 

