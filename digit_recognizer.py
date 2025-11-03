# -*- coding: utf-8 -*-
"""
Created on Wed Oct 29 09:21:54 2025

@author: Leonardo
"""

#%% Bibliotecas
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from keras.models import Model
from keras.layers import Input, Dense
import numpy as np

#%% Leitura dos arquivos
df_train = pd.read_csv('dados/train.csv')
df_test = pd.read_csv('dados/test.csv')
df_submission = pd.read_csv('dados/sample_submission.csv')


#%% Separa os dados X e y
X_train = df_train.iloc[:,1:]
y_train = df_train.iloc[:,0]

# Normaliza os dados
X_train = X_train / 255
df_test = df_test/255

# Cria a rede neural
model = keras.Sequential([
    Dense(100, input_shape=(784,), activation='relu'),
    Dense(100, activation='relu'),
    Dense(100, activation='sigmoid'),
    Dense(10, activation='sigmoid')
    ])

model.compile(optimizer='adam', 
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy']
    )

# Treina o modelo
model.fit(X_train, y_train, epochs=5)

# Predict
y_pred = model.predict(df_test)

y_pred[0]

np.argmax(y_pred[0])

# Labels
y_pred_labels = [np.argmax(i) for i in y_pred]

# Tabela com os valores previstos
coluna_image = [i+1 for i in range(len(df_test))]
df_predict = pd.concat([pd.DataFrame(coluna_image), pd.DataFrame(y_pred_labels)], axis=1)
df_predict.columns = ['ImageId', 'Label']


# Exporta os valores previst
df_predict.to_csv('resultados/df_predict.csv', sep=',', index=False)


