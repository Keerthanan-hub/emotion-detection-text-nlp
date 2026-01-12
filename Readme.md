# AI-Powered Emotion Detection from Text

## Overview
This project focuses on detecting human emotions from text using Natural Language Processing (NLP) and Machine Learning techniques.
It supports English and Hinglish (Hindi-English mixed) sentences and also considers emojis to improve emotion prediction.

The system classifies text into five emotion categories:
- Happy
- Sad
- Angry
- Fear
- Neutral

## Problem Statement
People express emotions online using mixed languages and emojis.
Traditional emotion detection systems struggle to understand such inputs.
This project aims to handle real-world user text more effectively.

## Dataset
A small labeled dataset is used for demonstration purposes.
Each data sample contains:
- `text` : User sentence
- `emotion` : Corresponding emotion label

Example emotions include happy, sad, angry, fear, and neutral.

## Workflow
1. Dataset collection
2. Text preprocessing
   - Lowercasing
   - Removing special characters
   - Stopword removal
   - Lemmatization
   - Hinglish to English word mapping
3. Feature extraction using TF-IDF
4. Model training using Logistic Regression
5. Model evaluation using accuracy and confusion matrix
6. Emotion prediction for user input
7. Emoji-based emotion boosting

## Emoji-Based Emotion Handling
Emojis are strong indicators of emotions.
If an emoji is detected in the input text, the system boosts the prediction using predefined emoji–emotion mapping.

## Technologies Used
- Python
- Pandas
- NLTK
- Scikit-learn
- Matplotlib

## How to Run the Project
1. Install required Python libraries
2. Keep the Python file in the same folder
3. Run the Python script
4. Enter a sentence when prompted to get the predicted emotion

## Output
- Displays model accuracy
- Shows classification report
- Visualizes confusion matrix
- Predicts emotion for sample inputs and user input

## Real-World Applications
- Social media sentiment analysis
- Mental health monitoring
- Customer feedback analysis
- Chatbots and virtual assistants
- Online education platforms

## Conclusion
This project demonstrates how machine learning and NLP can be combined with multilingual text handling and emoji understanding to build an effective emotion detection system.
# emotion-detection-text-nlp
