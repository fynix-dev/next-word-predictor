import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # hide TensorFlow warnings

from flask import Flask, request, jsonify
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow import keras
import pickle
import numpy as np

app = Flask(__name__)

# -------- Load model and tokenizer once at startup --------
MODEL_PATH = "next_word_pred_acc68_val87_v1.keras"
TOKENIZER_PATH = "tokenizer.pkl"
max_sequence_len = 18

model = keras.models.load_model(MODEL_PATH)

with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)
print("✅ Model and tokenizer loaded successfully!")


# -------- Helper function to get top 3 predictions --------
def get_top_n_predictions(preds, tokenizer, top_n=3):
    """
    Returns top N predicted words and their probabilities as a list of dicts.
    """
    preds = preds[0]  # flatten batch
    top_indices = preds.argsort()[-top_n:][::-1]  # top n indices (descending)
    total = np.sum(preds)
    
    index_to_word = {index: word for word, index in tokenizer.word_index.items()}
    results = []

    for idx in top_indices:
        word = index_to_word.get(idx, "<unknown>")
        prob = float(preds[idx] / total * 100)  # percentage
        results.append({"word": word, "probability": round(prob, 2)})

    return results


# -------- API routes --------

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Next Word Predictor API is running!"})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data or "text" not in data:
            return jsonify({"error": "Please send JSON: {'text': 'your sentence', 'words_to_predict': n}"}), 400

        text = data["text"]
        words_to_predict = int(data.get("words_to_predict", 1))

        predictions_log = []  # store top 3 for each step

        for step in range(words_to_predict):
            token_list = tokenizer.texts_to_sequences([text])[0]
            token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding="pre")
            
            preds = model.predict(token_list, verbose=0)

            top_predictions = get_top_n_predictions(preds, tokenizer, top_n=3)
            predictions_log.append({
                "step": step + 1,
                "input_so_far": text,
                "top_predictions": top_predictions
            })

            # Append the most likely word to seed text for the next iteration
            text += " " + top_predictions[0]["word"]

        return jsonify({"predicted_text": text, "predictions": predictions_log})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
