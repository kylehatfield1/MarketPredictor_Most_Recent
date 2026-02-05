
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from pickle import load

from filelock import FileLock
from sklearn.metrics import mean_absolute_error

import AttributeTables as tables
import FileHandler as fh
import Model


def TrainModel(interval, 
               layers,
               model_width_multiplier, 
               batch_size, 
               dropout_within, 
               dropout_between,
               L1,
               L2,
               learning_rate,
               b_reduce_lr,
               norm_layer,
               dense_layers,
               model_shape,
               bidirectional,
               epochs = 700,
               early_stop_patience = 50):

    param_path = f"{interval}_{layers}_{model_width_multiplier}_{batch_size}_{dropout_within}_{dropout_between}_{L1}_{L2}_{learning_rate}_{b_reduce_lr}_{norm_layer}_{dense_layers}_{model_shape}_{bidirectional}"
    lock_path = "Data/Results/training_results.csv.lock"
    csv_path = 'Data/Results/training_results.csv'
    with FileLock(lock_path):
        if os.path.exists(csv_path):
            # Read the existing CSV into a DataFrame
            df = pd.read_csv(csv_path)
            if param_path in df['param_path'].values:
                print("A model with this combination of perameters has already been trained. Skipping.")
                return
    
    # Redirect stdout and stderr
    out_dir = "Data/Logs/Training/out"
    error_dir = "Data/Logs/Training/errors"
    stdout_log_path = f'{out_dir}/{param_path}_stdout_log.txt'
    stderr_log_path = f'{error_dir}/{param_path}_error_log.txt'
    out_path = Path(out_dir)
    error_path = Path(error_dir)
    if not out_path.exists():
        out_path.mkdir(parents=True, exist_ok=True)
    if not error_path.exists():
        error_path.mkdir(parents=True, exist_ok=True)
    stdout_log = open(stdout_log_path, 'w')
    stderr_log = open(stderr_log_path, 'w')
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = stdout_log
    sys.stderr = stderr_log
    
    tf.keras.backend.clear_session()

    X_train, X_test, y_train, y_test = tables.LoadTables(interval)
        
    # Define the LSTM model
    
    model = Model.BuildModel(X_train.shape, 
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
                             bidirectional)
    
    checkpoint_filepath = f'Data/Model_weights/{param_path}'
    
    print('\nFile path:', checkpoint_filepath, '\n')
    
    model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(filepath=checkpoint_filepath, 
                                                                   monitor='val_loss', 
                                                                   mode='min', 
                                                                   save_best_only=True)   
    early_stopping_callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', 
                                                               patience=early_stop_patience, 
                                                               restore_best_weights=True)
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',
                                                     factor=0.5,
                                                     patience=5,
                                                     min_lr=1e-6,
                                                     cooldown=0,
                                                     verbose=1)
    call_backs = [model_checkpoint_callback, early_stopping_callback]
    if b_reduce_lr:
        call_backs.append(reduce_lr)
    
    time_start = pd.Timestamp.now()
    history = model.fit(x = X_train, 
                        y = y_train, 
                        epochs = epochs, 
                        batch_size = batch_size, 
                        validation_data = (X_test, y_test), 
                        callbacks=call_backs)
    time_end = pd.Timestamp.now()
    training_time = time_end - time_start
    
    model = tf.keras.models.load_model(checkpoint_filepath)
    
    scaler = load(open(fh.DataDirctory + '/Scalers/y_scaler_interval_' + str(interval) + '.pkl', 'rb'))
    predictions = model.predict(x = X_test).astype(np.float32).reshape(-1, 1)
    predictions = scaler.inverse_transform(predictions)
    predictions = predictions.flatten()
    
    y_test = y_test.reshape(-1, 1)
    y_test = scaler.inverse_transform(y_test)
    y_test = y_test.flatten()
    
    mae = mean_absolute_error(y_test, predictions)
    first_five_mae = mean_absolute_error(y_test[:5], predictions[:5])
    last_five_mae = mean_absolute_error(y_test[-5:], predictions[-5:])
    
    log_entry = {
        'interval': interval,
        'layers': layers,
        'model_width_multiplier': model_width_multiplier,
        'batch_size': batch_size,
        'dropout_within': dropout_within,
        'dropout_between': dropout_between,
        'L1': L1,
        'L2': L2,
        'learning_rate': learning_rate,
        'b_reduce_lr': b_reduce_lr,
        'norm_layer': norm_layer,
        'dense_layers': dense_layers,
        'model_shape': model_shape,
        'bidirectional': bidirectional,
        'model_path': checkpoint_filepath,
        'mae': mae,
        'first_five_mae': first_five_mae,
        'last_five_mae': last_five_mae,
        'training_time': training_time,
        'out_log': stdout_log_path,
        'error_log': stderr_log_path,
        'param_path': param_path
    }
    
    plot_path = f"Data/Plots/{param_path}_train_val_loss.png"
    log_entry['plot_path'] = plot_path
    loss_path = f"Data/Loss/{param_path}_loss.csv"
    log_entry['loss_path'] = loss_path
    loss_log = {
        'train_loss': history.history['loss'],
        'val_loss': history.history['val_loss']
        }
    pd.DataFrame().from_dict(loss_log).to_csv(loss_path, index=False)

    lock_path = "Data/Results/training_results.csv.lock"
    csv_path = 'Data/Results/training_results.csv'
    with FileLock(lock_path):
        if os.path.exists(csv_path):
            # Read the existing CSV into a DataFrame
            df = pd.read_csv(csv_path)
            
            # Check if the param_path exists
            if log_entry['param_path'] in df['param_path'].values:
                # Locate the index of the existing param_path
                index = df.index[df['param_path'] == log_entry['param_path']][0]
                
                # Update the existing row with new log_entry
                for key, value in log_entry.items():
                    df.at[index, key] = value
            else:
                # Append the new log_entry as a new row
                df = df.append(log_entry, ignore_index=True)
        else:
            # If the CSV doesn't exist, create a new DataFrame with log_entry
            df = pd.DataFrame([log_entry])
        
        # Save the updated DataFrame back to CSV
        df.to_csv(csv_path, index=False)
    
    
    for key in history.history:
        print(key)  
    
    training_loss = np.ravel(history.history['loss'])
    val_loss = np.ravel(history.history['val_loss'])
    val_mae = np.ravel(history.history['val_mae'])
    min_val_loss = min(val_loss)
    
    fig, axs = plt.subplots(3, figsize=(10, 8))

    axs[0].plot(training_loss, color='blue')
    axs[0].set_title(f"Training loss for Interval {interval} minutes")
    axs[0].set_xlabel("Time Steps")
    axs[0].set_ylabel("Loss")

    axs[1].plot(val_loss, color='green')
    axs[1].set_title(f"Validation loss for Interval {interval} minutes")
    axs[1].set_xlabel("Time Steps")
    axs[1].set_ylabel("Loss")
    
    axs[2].plot(val_mae, color='red')
    axs[2].set_title(f"Validation mae for Interval {interval} minutes")
    axs[2].set_xlabel("Time Steps")
    axs[2].set_ylabel("mae")

    plt.tight_layout()
    #plt.show()
    plt.savefig(plot_path)
    plt.close()
    
    print('model with min training loss: ' + str(np.argmin(training_loss) + 1))
    print('min: ' + str(min(training_loss)))   
     
    print('model with min training validation loss: ' + str(np.argmin(val_loss) + 1))
    print('min: ' + str(min_val_loss))  
    
    print(f'y_test[:5]: {y_test[:5]}')
    print(f'predictions[:5]: {predictions[:5]}')
    print(f'max y_test: {max(y_test)}')
    print(f'max predictions: {max(predictions)}')
    print(f'min y_test: {min(y_test)}')
    print(f'min predictions: {min(predictions)}')
    print("Best mae:", mae)
    print("Best first 5 mae:", first_five_mae)
    print("Best last 5 mae:", last_five_mae)
    print(f"Training Time: {training_time}")
    
    sys.stdout.flush()
    sys.stderr.flush()
    stdout_log.close()
    stderr_log.close()
    sys.stdout = original_stdout
    sys.stderr = original_stderr
    #return model
        



