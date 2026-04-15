from flask import Flask, render_template, request, jsonify
import pickle
import json

app = Flask(__name__)

# Load the trained model
model = pickle.load(open('emotion_classifier_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text = data.get('text', '').strip()
    
    if not text:
        return jsonify({'error': 'Please enter some text'}), 400
    
    try:
        # Get prediction
        emotion = model.predict([text])[0]
        probabilities = model.predict_proba([text])[0]
        
        # Create emotion confidence dictionary
        emotion_scores = {}
        for i, emot in enumerate(model.classes_):
            emotion_scores[emot] = float(probabilities[i])
        
        # Sort by confidence
        sorted_emotions = sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)
        
        return jsonify({
            'text': text,
            'emotion': emotion,
            'confidence': float(emotion_scores[emotion]),
            'all_emotions': dict(sorted_emotions)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/emotions')
def get_emotions():
    return jsonify({'emotions': list(model.classes_)})

if __name__ == '__main__':
    print("="*60)
    print("Emotion Classifier Web UI")
    print("="*60)
    print("\n✓ Model loaded successfully!")
    print(f"✓ Emotions available: {', '.join(model.classes_)}")
    print("\n🌐 Starting server at http://localhost:5000")
    print("Press Ctrl+C to stop\n")
    app.run(debug=True, port=5000)
