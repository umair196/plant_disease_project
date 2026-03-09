# 🌿 Plant Disease Classification App

A deep learning-based plant leaf disease classification project built with **TensorFlow**, **MobileNetV2**, and **Streamlit**.

## Project Overview

This project predicts the most likely disease class from a plant leaf image.  
It uses a **pretrained MobileNetV2 model** with transfer learning to classify uploaded images and display:

- predicted disease name
- source / sample type
- confidence score
- top 3 predictions
- disease information
- common symptoms
- basic prevention tips

## Features

- Upload a plant leaf image
- Predict disease using a trained deep learning model
- Show confidence score
- Display top 3 predictions
- Human-readable disease labels
- Source/sample type display
- Disease explanation and prevention tips
- Colorful Streamlit web app interface

## Model Details

- **Model:** MobileNetV2
- **Framework:** TensorFlow / Keras
- **Image Size:** 128 x 128
- **Task:** Plant disease image classification
- **Approach:** Transfer Learning

## Dataset

The model was trained on plant leaf images where labels were extracted from image filenames.  
The learned source classes included:

- `YLCV_NREC`
- `YLCV_GCREC`
- `UF.GRC_YLCV_Lab`

These were mapped into a more human-readable disease label:

- **Tomato Yellow Leaf Curl Virus**

## Project Structure

```text
plant-disease-project/
│
├── model/
│   ├── plant_disease_from_root_images.keras
│   └── plant_classes.json
│
├── data/
├── outputs/
├── app.py
├── predict.py
├── requirements.txt
└── README.md