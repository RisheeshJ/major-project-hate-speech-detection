# Hate Speech Detection with BERT

## Overview
This project is a hate speech classification model that fine-tunes BERT to improve accuracy. It includes a web application built with Flask, allowing users to input text/audio/video-based speech for classification.

## Features
- Fine-tuned BERT model for hate speech detection
- Web interface built with Flask
- Support for text/audio/video input
- Translation support using Deep Translator
- Dataset sourced from Kaggle ([Hate Speech and Offensive Language Dataset](https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset))

## Project Structure
```
│── static/                  # Static assets (CSS, JavaScript, etc.)
│── templates/               # HTML templates for Flask
│── app.py                   # Main Flask web application
│── BERT_finetune.ipynb      # Jupyter Notebook for fine-tuning BERT
│── faster.py                # Translation script using Deep Translator
│── labeled_data.xlsx        # Kaggle dataset for training
│── requirements.txt         # List of required dependencies
```

## Setup Instructions

### 1. Install Dependencies
Make sure you have Python installed. You can install required dependencies using:
```bash
pip install -r requirements.txt
```

### 2. Run the Web Application
To start the Flask web app, run:
```bash
python app.py
```
The application will be available at `http://127.0.0.1:5000/`.

### 3. Model Training 
If you want to fine-tune the BERT model yourself, open `BERT_finetune.ipynb` and execute the cells. This requires GPU resources.

## Notes
- The trained model is **not included** in this repository. You will need to train or download it separately.
- The dataset is from Kaggle, and a direct link is provided above.

## Future Improvements
- Optimize model deployment with Hugging Face or ONNX
- Add more dataset sources for better generalization

