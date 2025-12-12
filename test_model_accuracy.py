import os
import sys
import numpy as np
from sklearn.metrics import accuracy_score
from model import DeepfakeDetector
from data_preprocessing import DataPreprocessor
import config

# Initialize detector
detector = DeepfakeDetector()

# Load model if it exists
model_path = f"{config.PATHS['model_save_path']}best_model.h5"
if os.path.exists(model_path):
    detector.load_model(model_path)
    print("Model loaded successfully!")
else:
    print("Warning: No trained model found.")
    sys.exit(1)

def preprocess_image(image_path):
    """Preprocess image for prediction"""
    try:
        import cv2
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not load image: {image_path}")
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize image
        image = cv2.resize(image, (config.MODEL_CONFIG["input_size"][0], config.MODEL_CONFIG["input_size"][1]))
        
        # Normalize
        image = image.astype(np.float32) / 255.0
        
        return image
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

def test_model_accuracy():
    """Test model accuracy on a sample of the dataset"""
    try:
        if detector.model is None:
            print("Error: Model not loaded")
            return
        
        # Create data preprocessor
        preprocessor = DataPreprocessor()
        
        # Create a small dataset for evaluation (using only 1% for quick response)
        X_train, X_val, y_train, y_val = preprocessor.create_dataset(use_sample=True, sample_ratio=0.01)
        
        print(f"Dataset created. X_val length: {len(X_val)}, y_val length: {len(y_val)}")
        
        # Use the validation set as our test set
        X_test, y_test = X_val, y_val
        
        # Make predictions on test set
        y_pred = []
        y_true = []
        
        # Limit to first 10 samples for quick response
        limit = min(10, len(X_test))
        
        print(f"Processing {limit} samples...")
        
        for i in range(limit):
            print(f"Processing sample {i}: {X_test[i]}")
            # Preprocess image
            processed_image = preprocess_image(X_test[i])
            
            if processed_image is not None:
                # Make prediction
                processed_image = np.expand_dims(processed_image, axis=0)  # Add batch dimension
                prediction = detector.model.predict(processed_image, verbose=0)
                predicted_class = np.argmax(prediction[0])
                y_pred.append(predicted_class)
                y_true.append(y_val[i])
                print(f"Sample {i}: predicted={predicted_class}, true={y_val[i]}")
            else:
                print(f"Sample {i}: Failed to preprocess image {X_test[i]}")
        
        print(f"Total predictions made: {len(y_pred)}")
        
        if len(y_pred) == 0:
            print("Error: No predictions were made")
            return
        
        # Calculate accuracy
        accuracy = accuracy_score(y_true, y_pred)
        print(f"Accuracy: {accuracy*100:.2f}%")
        
    except Exception as e:
        print(f"Error calculating model accuracy: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_model_accuracy()