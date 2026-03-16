from flask import Flask, request, jsonify, send_from_directory
import os
import base64
from io import BytesIO
from PIL import Image
from transformers import pipeline

app = Flask(__name__, static_folder='.', static_url_path='')

# allow local frontend to call this API (development only)
@app.after_request
def apply_cors(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
    return response

# Local model defaults; no external HF inference API required
DEFAULT_TEXT_MODEL = 'distilbert-base-uncased-finetuned-sst-2-english'
DEFAULT_IMAGE_MODEL = 'google/vit-base-patch16-224'

# lazy pipelines
text_pipeline = None
image_pipeline = None

@app.route('/api/ping', methods=['GET'])
def ping():
    return jsonify({
        'status': 'up',
        'service': 'face_API/update4',
        'models': [DEFAULT_TEXT_MODEL, DEFAULT_IMAGE_MODEL],
    }), 200

@app.route('/api/classify', methods=['POST'])
def classify():
    global text_pipeline, image_pipeline

    data = request.get_json(force=True)
    mode = data.get('mode', 'text')
    model = data.get('model')
    inputs = data.get('data')

    if not mode or not inputs:
        return jsonify({'error': 'mode and data are required'}), 400

    if mode == 'text':
        if not model:
            model = DEFAULT_TEXT_MODEL

        if text_pipeline is None or text_pipeline.model.name_or_path != model:
            try:
                text_pipeline = pipeline('text-classification', model=model)
            except Exception as e:
                return jsonify({'error': 'local model load failed', 'message': str(e)}), 500

        try:
            results = text_pipeline(inputs, truncation=True)
        except Exception as e:
            return jsonify({'error': 'inference failed', 'message': str(e)}), 500

        return jsonify({'model': model, 'mode': mode, 'input': inputs, 'result': results})

    elif mode == 'image':
        if not model:
            model = DEFAULT_IMAGE_MODEL

        if image_pipeline is None or image_pipeline.model.name_or_path != model:
            try:
                image_pipeline = pipeline('image-classification', model=model)
            except Exception as e:
                return jsonify({'error': 'local model load failed', 'message': str(e)}), 500

        try:
            image_bytes = base64.b64decode(inputs)
            image = Image.open(BytesIO(image_bytes)).convert('RGB')
            results = image_pipeline(image)
        except Exception as e:
            return jsonify({'error': 'inference failed', 'message': str(e)}), 500

        return jsonify({'model': model, 'mode': mode, 'result': results})

    else:
        return jsonify({'error': f'unsupported mode: {mode}'}), 400


@app.route('/', methods=['GET'])
def serve_frontend():
    return send_from_directory('.', 'index.html')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
