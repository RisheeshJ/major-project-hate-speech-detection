import os
#import pickle
from flask import Flask, request, render_template
from faster import preprocess  
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import speech_recognition as sr  # For audio file processing
from moviepy.editor import VideoFileClip # For video processing



model_path = "INSERT PATH TO TRAINED MODEL"
# Load pre-trained tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)



def prediction(input_text):
    # Tokenization
    inputs = tokenizer(input_text, return_tensors="pt", padding=True, truncation=True)

    # Prediction
    with torch.no_grad():
        outputs = model(**inputs)

   

    # Get predicted label
    predicted_label_id = torch.argmax(outputs.logits, dim=1).item()
    predicted_label = model.config.id2label[predicted_label_id]

    
    return predicted_label



app = Flask(__name__)



@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    '''
    For rendering results on HTML GUI
    '''   
    
    sample_text = request.form.get('Speech', '')
    data = preprocess(sample_text)
    out = prediction(data)

    return render_template('index.html', prediction_text='The speech is:  {}'.format(out))



@app.route('/predict_audio', methods=['POST'])
def predict_audio():
    '''
    For predicting on audio files
    '''
    # Check if audio file is present in the request
    if 'audio_file' not in request.files:
        return render_template('index.html', prediction_text='No audio file uploaded')
    
    audio_file = request.files['audio_file']

    # Save the audio file temporarily
    audio_path = 'temp_audio.wav'
    audio_file.save(audio_path)

    # Process the audio file
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_path) as audio:
        audio_data = recognizer.record(audio)
        speech = recognizer.recognize_google(audio_data)

    os.remove(audio_path)  # Remove the temporary audio file

    # Preprocess the speech (if needed)
    data = preprocess(speech)

    # Make prediction
    out = prediction(data)

    return render_template('index.html', prediction_text='The speech is: {}'.format(out))



@app.route('/predict_video', methods=['POST'])
def predict_video():
    '''
    For predicting on video files
    '''
    # Check if video file is present in the request
    if 'video_file' not in request.files:
        return render_template('index.html', prediction_text='No video file uploaded')
    
    # Process the video file 
    video_file = request.files['video_file']

    # Save the video file temporarily
    video_path = 'temp_video.mp4'
    video_file.save(video_path)

    # Extract audio from the video
    audio_path = 'temp_audio.wav'
    with VideoFileClip(video_path) as video:
        audio = video.audio
        audio.write_audiofile(audio_path)

    # Process the extracted audio
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_path) as audio:
        audio_data = recognizer.record(audio)
        speech = recognizer.recognize_google(audio_data)

    os.remove(video_path)  # Remove the temporary video file
    os.remove(audio_path)  # Remove the temporary audio file

    # Preprocess the speech 
    data = preprocess(speech)

    # Make prediction
    out = prediction(data)

    return render_template('index.html', prediction_text='The speech from video is: {}'.format(out))


if __name__ == "__main__":
    app.run(debug=True)
