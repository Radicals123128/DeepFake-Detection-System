import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from data_preprocessing import DataPreprocessor
from model import DeepfakeDetector
import config

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def preprocess_image_for_prediction(image_path):
    """Preprocess a single image for prediction"""
    try:
        # Load image
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize image
        image = cv2.resize(image, (config.MODEL_CONFIG["input_size"][0], config.MODEL_CONFIG["input_size"][1]))
        
        # Normalize
        image = image.astype(np.float32) / 255.0
        image = (image - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        
        return image
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None

def main():
    print("=== Deepfake Detection Model Evaluation (Quick Test) ===")
    
    # Initialize the detector
    detector = DeepfakeDetector()

    # Load the trained model
    model_path = f"{config.PATHS['model_save_path']}best_model.h5"
    if os.path.exists(model_path):
        detector.load_model(model_path)
        print("Model loaded successfully!")
    else:
        print(f"Model not found at {model_path}. Please train the model first.")
        return

    # Create data preprocessor
    preprocessor = DataPreprocessor()

    # Create dataset (this will use the existing dataset structure)
    print("\nCreating test dataset...")
    X_train, X_val, y_train, y_val = preprocessor.create_dataset()

    # For evaluation, we'll use a smaller subset of the validation set as our test set
    # Take only the first 100 samples for quick evaluation
    X_test = X_val[:100]
    y_test = y_val[:100]

    print(f"Test set size: {len(X_test)} samples")
    print(f"Real samples: {sum(1 for y in y_test if y == 0)}")
    print(f"Fake samples: {sum(1 for y in y_test if y == 1)}")

    # Make predictions on test set
    print("\nMaking predictions on test set...")
    y_pred = []
    y_true = []

    for i, (image_path, true_label) in enumerate(zip(X_test, y_test)):
        # Preprocess image
        processed_image = preprocess_image_for_prediction(image_path)
        
        if processed_image is not None and detector.model is not None:
            # Make prediction
            predicted_class, confidence, full_prediction = detector.predict(processed_image)
            y_pred.append(predicted_class)
            y_true.append(true_label)
        
        # Print progress
        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(X_test)} images")

    print(f"Successfully processed {len(y_pred)} images for evaluation")

    # Calculate accuracy
    accuracy = accuracy_score(y_true, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

    # Detailed classification report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Real', 'Fake']))

    # Generate confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Print confusion matrix values
    print("\nConfusion Matrix:")
    print(cm)
    print(f"\nTrue Negatives (Real correctly classified as Real): {cm[0, 0]}")
    print(f"False Positives (Real incorrectly classified as Fake): {cm[0, 1]}")
    print(f"False Negatives (Fake incorrectly classified as Real): {cm[1, 0]}")
    print(f"True Positives (Fake correctly classified as Fake): {cm[1, 1]}")

    # Calculate additional metrics
    tn, fp, fn, tp = cm.ravel()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    print("\nAdditional Performance Metrics:")
    print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall (Sensitivity): {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1-Score: {f1_score:.4f} ({f1_score*100:.2f}%)")
    print(f"Specificity: {specificity:.4f} ({specificity*100:.2f}%)")

    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Real', 'Fake'], 
                yticklabels=['Real', 'Fake'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Save the confusion matrix plot
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("\nConfusion matrix plot saved as 'confusion_matrix.png'")
    
    # Show the plot
    plt.show()

if __name__ == "__main__":
    main()