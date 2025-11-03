# 🧠 Digit Recognizer – MNIST Handwritten Digit Classification

This project applies fundamental **computer vision** and **deep learning** concepts using the **MNIST dataset**, a classic benchmark for image classification. It was developed as part of the Kaggle competition ["Digit Recognizer"](https://www.kaggle.com/competitions/digit-recognizer), which challenges participants to correctly identify handwritten digits from thousands of images.

## 📄 Overview
The MNIST dataset ("Modified National Institute of Standards and Technology") contains 70,000 grayscale images of handwritten digits (0–9), each sized **28x28 pixels**. The goal is to build a model capable of recognizing the correct digit from these pixel patterns.  

This project demonstrates a simple yet effective **neural network** implementation using **TensorFlow/Keras**, designed to classify these images based on pixel intensity.

## ⚙️ Methodology
1. **Data Preparation**  
   - Loaded `train.csv` and `test.csv` from Kaggle’s dataset.  
   - Normalized pixel values to a [0,1] range by dividing by 255.  
   - Split features (`X_train`) and labels (`y_train`).

2. **Model Architecture**
   ```python
   model = keras.Sequential([
       Dense(100, input_shape=(784,), activation='relu'),
       Dense(100, activation='relu'),
       Dense(100, activation='sigmoid'),
       Dense(10, activation='sigmoid')
   ])
   ```
   - Three hidden layers with 100 neurons each.  
   - ReLU and Sigmoid activations for non-linearity.  
   - Output layer with 10 neurons (one per digit).

3. **Training**
   - Optimizer: `Adam`  
   - Loss function: `sparse_categorical_crossentropy`  
   - Epochs: `5`  
   - Evaluation metric: `accuracy`

4. **Prediction and Submission**
   - The trained model predicts labels for the test dataset.  
   - Results are exported as a CSV file (`df_predict.csv`) in the format:
     ```
     ImageId,Label
     1,0
     2,1
     3,9
     ...
     ```

## 🧩 Skills Practiced
- Image preprocessing and normalization  
- Neural network design with Keras  
- Classification using softmax-like outputs  
- Model training and evaluation  
- CSV submission formatting for Kaggle  

## 📚 References
- [Kaggle: Digit Recognizer Competition](https://www.kaggle.com/competitions/digit-recognizer)  
- [MNIST Dataset – Yann LeCun](http://yann.lecun.com/exdb/mnist/)  
- TensorFlow / Keras official documentation  
