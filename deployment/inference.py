
import json
import os
import numpy as np
import tensorflow as tf

def model_fn(model_dir):
    model_path = os.path.join(model_dir, 'model.keras')
    return tf.keras.models.load_model(model_path)

def input_fn(request_body, content_type='application/json'):
    if content_type != 'application/json':
        raise ValueError(f'Unsupported content type: {content_type}')
    payload = json.loads(request_body)
    x = np.array(payload['instances'], dtype=np.float32)
    return x

def predict_fn(input_data, model):
    preds = model.predict(input_data, verbose=0)
    return preds

def output_fn(prediction, accept='application/json'):
    if accept != 'application/json':
        raise ValueError(f'Unsupported accept type: {accept}')
    return json.dumps({'predictions': prediction.tolist()}), accept
