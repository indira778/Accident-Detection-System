import numpy as np
from tensorflow.keras.models import load_model

class AccidentDetectionCNN:
    class_names = ['Accident', 'No Accident']

    def __init__(self, model_file):
        self.model = load_model(model_file)
        self.model.make_predict_function()

    def predict_accident(self, img):
        # img: shape (1, 224, 224, 3), normalized 0-1
        preds = self.model.predict(img)
        idx = np.argmax(preds)
        return AccidentDetectionCNN.class_names[idx], preds
