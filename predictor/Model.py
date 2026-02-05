# -*- coding: utf-8 -*-
"""
Created on Thu Apr 27 11:24:37 2023

@author: Kyle
"""
import tensorflow as tf

#from tensorflow.compat.v1.keras.layers import CuDNNLSTM
from tensorflow.keras import Model, regularizers
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, LayerNormalization, Bidirectional



def BuildModel(x_shape, 
               layers, 
               model_width_multiplier, 
               dropout_within, 
               dropout_between,
               L1,
               L2,
               learning_rate, 
               norm_layer,
               dense_layers,
               model_shape, 
               bidirectional):
    if norm_layer == 'Layer':
        use_layer_norm = True
    elif norm_layer == 'None':
        use_layer_norm = False
    else:
        raise ValueError(f'Invalid norm_layer value: {norm_layer}')
    if bidirectional == 'True':
        use_bidirectional = True
    elif bidirectional == 'False':
        use_bidirectional = False
    else:
        raise ValueError(f'Invalid bidirectional value: {bidirectional}')
    min_units = 32
    model_width = x_shape[2] * model_width_multiplier
    regularizer = regularizers.l1_l2(l1=L1, l2=L2)
    
    inputs = Input(shape=(x_shape[1], x_shape[2]))
    
    modelBody = inputs
    for i in range(layers):
        if model_shape == 'funnel':
            units = max(model_width // (2 ** i), min_units)
        elif model_shape == 'straight':
            units = model_width
        else:
            raise ValueError(f'Invalid model_shape value: {model_shape}')
        return_seq = True if i < layers - 1 else False
        
        # LSTM layer with within-layer dropout
        if use_bidirectional:
            modelBody = Bidirectional(LSTM(units=units, 
                             return_sequences=return_seq, 
                             dropout=dropout_within, 
                             kernel_regularizer=regularizer))(modelBody)
        else:
            modelBody = LSTM(units=units, 
                             return_sequences=return_seq, 
                             dropout=dropout_within, 
                             kernel_regularizer=regularizer)(modelBody)
        
        # Optional normalization
        if use_layer_norm:
            modelBody = LayerNormalization()(modelBody)
        
        # Dropout layer between LSTM layers
        if dropout_between > 0:
            modelBody = Dropout(rate=dropout_between)(modelBody)
    
    # Fully connected layer
    for i in range(dense_layers):
        if model_shape == 'funnel':
            dense_units = max(units // (2 ** i), min_units)
        elif model_shape == 'straight':
            dense_units = model_width
        else:
            raise ValueError(f'Invalid model_shape value: {model_shape}')
        modelBody = Dense(units=dense_units, activation='relu', kernel_regularizer=regularizer)(modelBody)
    
    # Output layer with linear activation
    output = Dense(units=1, activation='linear')(modelBody)
    
    model = Model(inputs=inputs, outputs=output)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss='mse', metrics = ['mae'])
    model.summary()
    
    return model

# tf.keras.losses.Huber(delta=1.0)