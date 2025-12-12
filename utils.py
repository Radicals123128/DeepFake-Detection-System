"""
Utility functions for deepfake detection system
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import json
from datetime import datetime

def create_directory_structure():
    """Create necessary directories"""
    directories = [
        'models',
        'logs',
        'results',
        'uploads',
        'static',
        'templates'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")

def save_prediction_result(result, filename=None):
    """Save prediction result to JSON file"""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"prediction_{timestamp}.json"
    
    with open(f"results/{filename}", 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"Prediction result saved to: results/{filename}")

def visualize_prediction(image_path, prediction, confidence, save_path=None):
    """Visualize prediction result"""
    
    # Load image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Show original image
    ax1.imshow(image)
    ax1.set_title('Original Image', fontsize=14)
    ax1.axis('off')
    
    # Show prediction
    colors = ['green' if prediction == 'Real' else 'red']
    ax2.bar(['Real', 'Fake'], [1-confidence, confidence] if prediction == 'Real' else [confidence, 1-confidence], 
            color=['green', 'red'])
    ax2.set_title(f'Prediction: {prediction} (Confidence: {confidence:.2f})', fontsize=14)
    ax2.set_ylabel('Probability')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    
    plt.show()

def calculate_model_metrics(y_true, y_pred):
    """Calculate comprehensive model metrics"""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted'),
        'recall': recall_score(y_true, y_pred, average='weighted'),
        'f1_score': f1_score(y_true, y_pred, average='weighted')
    }
    
    return metrics

def generate_model_report(history, test_metrics, save_path='results/model_report.txt'):
    """Generate comprehensive model report"""
    
    report = f"""
DEEPFAKE DETECTION MODEL REPORT
Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
{'='*50}

TRAINING SUMMARY:
- Total Epochs: {len(history.history['loss'])}
- Final Training Accuracy: {history.history['accuracy'][-1]:.4f}
- Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}
- Best Validation Accuracy: {max(history.history['val_accuracy']):.4f}

TEST METRICS:
- Accuracy: {test_metrics.get('accuracy', 'N/A'):.4f}
- Precision: {test_metrics.get('precision', 'N/A'):.4f}
- Recall: {test_metrics.get('recall', 'N/A'):.4f}
- F1-Score: {test_metrics.get('f1_score', 'N/A'):.4f}

TRAINING HISTORY:
Epoch\tTrain Loss\tVal Loss\tTrain Acc\tVal Acc
{'-'*50}
"""
    
    for i in range(len(history.history['loss'])):
        report += f"{i+1}\t{history.history['loss'][i]:.4f}\t\t{history.history['val_loss'][i]:.4f}\t\t"
        report += f"{history.history['accuracy'][i]:.4f}\t\t{history.history['val_accuracy'][i]:.4f}\n"
    
    with open(save_path, 'w') as f:
        f.write(report)
    
    print(f"Model report saved to: {save_path}")

def preprocess_for_gradcam(model, image, layer_name):
    """Preprocess image for GradCAM visualization"""
    from tensorflow.keras import backend as K
    
    # Get the layer output
    layer_output = model.get_layer(layer_name).output
    
    # Create a model that maps the input image to the activations
    # of the last conv layer as well as the output predictions
    grad_model = tf.keras.models.Model(
        [model.inputs], [layer_output, model.output]
    )
    
    # Compute the gradient of the top predicted class for our input image
    # with respect to the activations of the last conv layer
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]
    
    # Extract filters and gradients
    grads = tape.gradient(loss, conv_outputs)
    
    # Compute guided gradients
    cast_conv_outputs = tf.cast(conv_outputs > 0, "float32")
    cast_grads = tf.cast(grads > 0, "float32")
    guided_grads = cast_conv_outputs * cast_grads * grads
    
    # Average gradients spatially
    conv_outputs = conv_outputs[0]
    guided_grads = guided_grads[0]
    
    weights = tf.reduce_mean(guided_grads, axis=(0, 1))
    cam = tf.reduce_sum(tf.multiply(weights, conv_outputs), axis=-1)
    
    # Resize and normalize
    cam = cv2.resize(cam.numpy(), (224, 224))
    cam = np.maximum(cam, 0)
    cam = cam / cam.max()
    
    return cam

def apply_gradcam(image, cam, alpha=0.4):
    """Apply GradCAM visualization to image"""
    
    # Convert grayscale CAM to heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    
    # Resize image if needed
    if image.shape[:2] != (224, 224):
        image = cv2.resize(image, (224, 224))
    
    # Combine image with heatmap
    result = heatmap * alpha + image * (1 - alpha)
    result = np.uint8(result)
    
    return result

def benchmark_model(model, test_data, save_results=True):
    """Benchmark model performance"""
    import time
    
    start_time = time.time()
    
    # Make predictions
    predictions = model.predict(test_data, verbose=0)
    
    inference_time = time.time() - start_time
    
    # Calculate throughput
    num_samples = len(test_data)
    throughput = num_samples / inference_time
    
    benchmark_results = {
        'inference_time': inference_time,
        'num_samples': num_samples,
        'throughput_fps': throughput,
        'avg_inference_time_per_sample': inference_time / num_samples
    }
    
    if save_results:
        with open('results/benchmark_results.json', 'w') as f:
            json.dump(benchmark_results, f, indent=2)
    
    print(f"Benchmark Results:")
    print(f"- Total inference time: {inference_time:.2f} seconds")
    print(f"- Throughput: {throughput:.2f} FPS")
    print(f"- Average time per sample: {inference_time/num_samples:.4f} seconds")
    
    return benchmark_results
