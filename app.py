"""
Flask Web Application for Deepfake Detection
"""

import os
import numpy as np
from flask import Flask, request, render_template, jsonify, send_from_directory, url_for
from werkzeug.utils import secure_filename
from PIL import Image
import tensorflow as tf

# Try to import cv2, but handle if it's not available
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print("Warning: OpenCV (cv2) not available. Some features may be limited.")

from sklearn.metrics import accuracy_score
from model import DeepfakeDetector
from data_preprocessing import DataPreprocessor
import config

# Initialize Flask app
app = Flask(__name__)
app.config.from_mapping(config.FLASK_CONFIG)

# Initialize detector
detector = DeepfakeDetector()

# Load model if it exists
model_path = f"{config.PATHS['model_save_path']}best_model.h5"
if os.path.exists(model_path):
    detector.load_model(model_path)
    print("Model loaded successfully!")
else:
    print("Warning: No trained model found. Please train the model first.")

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in config.FLASK_CONFIG['ALLOWED_EXTENSIONS']

def preprocess_image(image_path):
    """Preprocess image for prediction"""
    if not CV2_AVAILABLE:
        # Fallback preprocessing using PIL
        try:
            from PIL import Image
            import numpy as np
            
            # Load image
            image = Image.open(image_path)
            image = image.convert('RGB')
            
            # Resize image
            image = image.resize((config.MODEL_CONFIG["input_size"][0], config.MODEL_CONFIG["input_size"][1]))
            
            # Convert to numpy array and normalize
            image = np.array(image, dtype=np.float32) / 255.0
            
            return image
        except Exception as e:
            print(f"Error preprocessing image with PIL: {e}")
            return None
    else:
        try:
            import numpy as np
            import cv2
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                print(f"Error: Could not load image {image_path}")
                return None
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize image
            image = cv2.resize(image, (config.MODEL_CONFIG["input_size"][0], config.MODEL_CONFIG["input_size"][1]))
            
            # Normalize
            image = image.astype(np.float32) / 255.0
            image = (image - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
            
            return image
        except Exception as e:
            print(f"Error preprocessing image with cv2: {e}")
            return None

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and prediction"""
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        try:
            # Secure filename
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Preprocess image
            processed_image = preprocess_image(filepath)
            
            if processed_image is None:
                return jsonify({'error': 'Error processing image'}), 400
            
            # Make prediction
            if detector.model is None:
                return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500
            
            predicted_class, confidence, full_prediction = detector.predict(processed_image)
            
            # Prepare result
            result = {
                'filename': filename,
                'prediction': 'Fake' if predicted_class == 1 else 'Real',
                'confidence': float(confidence),
                'real_probability': float(full_prediction[0]),
                'fake_probability': float(full_prediction[1])
            }
            
            # Clean up uploaded file
            os.remove(filepath)
            
            return jsonify(result)
            
        except Exception as e:
            print(f"Error processing file: {e}")
            return jsonify({'error': f'Error processing file: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/batch_upload', methods=['POST'])
def batch_upload():
    """Handle batch file upload"""
    
    if 'files' not in request.files:
        return jsonify({'error': 'No files uploaded'}), 400
    
    files = request.files.getlist('files')
    
    if not files or files[0].filename == '':
        return jsonify({'error': 'No files selected'}), 400
    
    results = []
    
    for file in files:
        if file and allowed_file(file.filename):
            try:
                # Secure filename
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                # Preprocess image
                processed_image = preprocess_image(filepath)
                
                if processed_image is not None and detector.model is not None:
                    # Make prediction
                    predicted_class, confidence, full_prediction = detector.predict(processed_image)
                    
                    result = {
                        'filename': filename,
                        'prediction': 'Fake' if predicted_class == 1 else 'Real',
                        'confidence': float(confidence),
                        'real_probability': float(full_prediction[0]),
                        'fake_probability': float(full_prediction[1])
                    }
                    results.append(result)
                
                # Clean up uploaded file
                os.remove(filepath)
                
            except Exception as e:
                print(f"Error processing file {file.filename}: {e}")
                results.append({
                    'filename': file.filename,
                    'error': f'Error processing file: {str(e)}'
                })
    
    return jsonify({'results': results})

@app.route('/model_info')
def model_info():
    """Get model information"""
    
    if detector.model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    info = {
        'model_loaded': True,
        'input_shape': config.MODEL_CONFIG["input_size"],
        'num_classes': config.MODEL_CONFIG["num_classes"],
        'model_name': config.MODEL_CONFIG["model_name"]
    }
    
    return jsonify(info)

@app.route('/detailed_model_info')
def detailed_model_info():
    """Get detailed model information"""
    
    if detector.model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Get model summary
        import io
        import sys
        
        # Capture model summary
        stringlist = []
        detector.model.summary(print_fn=lambda x: stringlist.append(x))
        summary = "\n".join(stringlist)
        
        info = {
            'model_loaded': True,
            'input_shape': config.MODEL_CONFIG["input_size"],
            'num_classes': config.MODEL_CONFIG["num_classes"],
            'model_name': config.MODEL_CONFIG["model_name"],
            'batch_size': config.MODEL_CONFIG["batch_size"],
            'learning_rate': config.MODEL_CONFIG["learning_rate"],
            'summary': summary
        }
        
        return jsonify(info)
    except Exception as e:
        # Fallback if summary fails
        info = {
            'model_loaded': True,
            'input_shape': config.MODEL_CONFIG["input_size"],
            'num_classes': config.MODEL_CONFIG["num_classes"],
            'model_name': config.MODEL_CONFIG["model_name"],
            'batch_size': config.MODEL_CONFIG["batch_size"],
            'learning_rate': config.MODEL_CONFIG["learning_rate"],
            'summary': 'Model summary not available'
        }
        return jsonify(info)

@app.route('/model_accuracy')
def model_accuracy():
    """Get model accuracy on a sample of the dataset"""
    print("Model accuracy endpoint called")
    try:
        if detector.model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Import the DataPreprocessor here to avoid issues
        from data_preprocessing import DataPreprocessor
        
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
            return jsonify({'error': 'No predictions were made'}), 500
        
        # Calculate accuracy
        from sklearn.metrics import accuracy_score
        accuracy = accuracy_score(y_true, y_pred)
        
        # Calculate additional metrics
        if len(y_pred) > 0 and len(set(y_true)) > 1:  # Ensure we have both classes
            from sklearn.metrics import precision_score, recall_score, f1_score
            precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        else:
            precision = recall = f1 = 0.0
        
        return jsonify({
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'samples_tested': len(y_pred),
            'accuracy_percentage': f"{accuracy*100:.2f}%"
        })
        
    except Exception as e:
        print(f"Error calculating model accuracy: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Error calculating model accuracy: {str(e)}'}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': detector.model is not None
    })

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)