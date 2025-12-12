# Deepfake Detection System

A comprehensive deepfake detection system using state-of-the-art deep learning techniques. This system can detect manipulated images with high accuracy using advanced CNN architectures with attention mechanisms.

## 🚀 Features

- **Advanced AI Model**: Uses EfficientNet-B4 with custom attention mechanisms
- **High Accuracy**: State-of-the-art performance on deepfake detection tasks
- **User-Friendly Interface**: Modern web interface with drag-and-drop functionality
- **Batch Processing**: Analyze multiple images simultaneously
- **Real-time Analysis**: Fast inference with confidence scores
- **Comprehensive Metrics**: Detailed performance analysis and visualization
- **REST API**: Easy integration with other applications

## 🏗️ Architecture

The system consists of several key components:

1. **Data Preprocessing Pipeline**: Handles image loading, augmentation, and normalization
2. **Deep Learning Model**: EfficientNet-B4 with spatial attention modules
3. **Training Pipeline**: Complete training with validation and metrics tracking
4. **Flask Web API**: RESTful API for model inference
5. **Modern Web Interface**: Responsive UI with real-time feedback

## 📁 Project Structure

```
├── app.py                 # Flask web application
├── model.py              # Deep learning model architecture
├── data_preprocessing.py # Data loading and preprocessing
├── train.py              # Training pipeline
├── config.py             # Configuration settings
├── utils.py              # Utility functions
├── requirements.txt      # Python dependencies
├── templates/
│   └── index.html       # Web interface
├── models/              # Saved model files
├── results/             # Training results and visualizations
├── logs/                # Training logs
└── uploads/             # Temporary file uploads
```

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd deepfake-detection-system
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare your dataset**:
   - Place real images in `Dataset/Train/Real/`
   - Place fake images in `Dataset/Train/Fake/`
   - The system will automatically balance the dataset

## 🚀 Quick Start

### 1. Train the Model

```bash
python train.py
```

This will:
- Load and preprocess your dataset
- Train the deepfake detection model
- Save the best model to `models/best_model.h5`
- Generate training visualizations and reports

### 2. Run the Web Application

```bash
python app.py
```

The web interface will be available at `http://localhost:5000`

### 3. Use the API

#### Single Image Analysis
```bash
curl -X POST -F "file=@image.jpg" http://localhost:5000/upload
```

#### Batch Analysis
```bash
curl -X POST -F "files=@image1.jpg" -F "files=@image2.jpg" http://localhost:5000/batch_upload
```

## 📊 Model Architecture

### Base Architecture
- **Backbone**: EfficientNet-B4 (pre-trained on ImageNet)
- **Input Size**: 224x224x3
- **Attention**: Spatial attention modules for focus on important regions
- **Output**: 2 classes (Real/Fake) with softmax activation

### Training Configuration
- **Optimizer**: Adam with learning rate 0.001
- **Loss Function**: Sparse categorical crossentropy
- **Batch Size**: 32
- **Epochs**: 50 (with early stopping)
- **Data Augmentation**: Horizontal flip, brightness/contrast, noise, blur

### Performance Features
- Early stopping to prevent overfitting
- Learning rate reduction on plateau
- Model checkpointing for best performance
- Comprehensive metrics tracking

## 🎯 Usage Examples

### Python API Usage

```python
from model import DeepfakeDetector
import cv2
import numpy as np

# Load the trained model
detector = DeepfakeDetector()
detector.load_model('models/best_model.h5')

# Load and preprocess image
image = cv2.imread('test_image.jpg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = cv2.resize(image, (224, 224))
image = image.astype(np.float32) / 255.0

# Make prediction
predicted_class, confidence, probabilities = detector.predict(image)
print(f"Prediction: {'Fake' if predicted_class == 1 else 'Real'}")
print(f"Confidence: {confidence:.2f}")
```

### Web Interface Usage

1. Open your browser and go to `http://localhost:5000`
2. Drag and drop an image or click "Choose File"
3. Wait for analysis results
4. View detailed prediction with confidence scores

## 📈 Performance Metrics

The system tracks various metrics during training and evaluation:

- **Accuracy**: Overall classification accuracy
- **Precision**: True positive rate for each class
- **Recall**: Sensitivity for each class
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed classification breakdown

## 🔧 Configuration

Modify `config.py` to adjust:

- Model architecture parameters
- Training hyperparameters
- Data preprocessing settings
- File paths and directories
- Flask application settings

## 📝 API Documentation

### Endpoints

#### POST `/upload`
Upload and analyze a single image.

**Request**: Multipart form data with `file` field
**Response**: JSON with prediction results

```json
{
  "filename": "image.jpg",
  "prediction": "Real",
  "confidence": 0.95,
  "real_probability": 0.95,
  "fake_probability": 0.05
}
```

#### POST `/batch_upload`
Upload and analyze multiple images.

**Request**: Multipart form data with multiple `files` fields
**Response**: JSON with array of results

#### GET `/model_info`
Get information about the loaded model.

#### GET `/health`
Health check endpoint.

## 🚀 Deployment

### Production Deployment

1. **Install production WSGI server**:
   ```bash
   pip install gunicorn
   ```

2. **Run with Gunicorn**:
   ```bash
   gunicorn -w 4 -b 0.0.0.0:8000 app:app
   ```

3. **Use with Nginx** (recommended for production):
   ```nginx
   server {
       listen 80;
       server_name your-domain.com;
       
       location / {
           proxy_pass http://127.0.0.1:8000;
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
       }
   }
   ```

### Docker Deployment

Create a `Dockerfile`:

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 5000

CMD ["python", "app.py"]
```

Build and run:
```bash
docker build -t deepfake-detector .
docker run -p 5000:5000 deepfake-detector
```

## 🔬 Advanced Features

### GradCAM Visualization
The system includes GradCAM visualization to show which parts of the image the model focuses on:

```python
from utils import preprocess_for_gradcam, apply_gradcam

# Generate GradCAM
cam = preprocess_for_gradcam(model, image, 'last_conv_layer')
visualization = apply_gradcam(image, cam)
```

### Model Ensemble
For improved accuracy, you can use multiple models:

```python
from model import EnsembleDetector

# Create ensemble
ensemble = EnsembleDetector(['model1.h5', 'model2.h5', 'model3.h5'])
prediction, confidence, probabilities = ensemble.predict_ensemble(image)
```

## 📊 Monitoring and Logging

The system includes comprehensive logging:

- Training progress and metrics
- Model performance tracking
- API request logging
- Error tracking and debugging

Logs are saved in the `logs/` directory with timestamps.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- EfficientNet architecture by Google Research
- TensorFlow/Keras for deep learning framework
- Flask for web framework
- Bootstrap for UI components

## 📞 Support

For questions, issues, or contributions, please:
- Open an issue on GitHub
- Contact the development team
- Check the documentation

## 🔄 Version History

- **v1.0.0**: Initial release with basic deepfake detection
- **v1.1.0**: Added attention mechanisms and improved accuracy
- **v1.2.0**: Added web interface and batch processing
- **v1.3.0**: Added ensemble methods and GradCAM visualization

---

**Note**: This system is designed for research and educational purposes. Always ensure you have proper authorization before analyzing images, and be aware of the ethical implications of deepfake detection technology.
