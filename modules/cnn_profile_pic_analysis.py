# modules/cnn_profile_pic_analysis.py
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np
import requests
from PIL import Image
from io import BytesIO

# Load once
model = MobileNetV2(weights='imagenet')

def is_profile_pic_suspicious(image_url: str) -> bool:
    try:
        response = requests.get(image_url, timeout=10)
        img = Image.open(BytesIO(response.content)).convert('RGB')
        img = img.resize((224, 224))

        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        preds = model.predict(img_array)
        top_preds = decode_predictions(preds, top=3)[0]

        # Flag as fake if it looks like art, logo, anime, etc.
        fake_indicators = ['comic', 'mask', 'cartoon', 'drawing', 'book_jacket', 'envelope', 'logo', 'toy']
        for _, label, prob in top_preds:
            if label.lower() in fake_indicators and prob > 0.4:
                return True
        return False
    except Exception as e:
        print(f"Image check failed: {e}")
        return True
