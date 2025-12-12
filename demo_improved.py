"""
Demo script showing how to use the improved deepfake detection system
"""

import os
import numpy as np
from data_preprocessing import DataPreprocessor
from model import DeepfakeDetector
from improved_train import ImprovedTrainingPipeline
import config

def demo_data_preprocessing():
    """Demonstrate improved data preprocessing"""
    print("=== Demo: Improved Data Preprocessing ===")
    
    # Create preprocessor
    preprocessor = DataPreprocessor()
    
    # Create dataset with 10% of data
    X_train, X_val, y_train, y_val = preprocessor.create_dataset(use_sample=True, sample_ratio=0.1)
    
    print(f"Created dataset with {len(X_train)} training samples and {len(X_val)} validation samples")
    print(f"Fake samples in training: {sum(y_train)}")
    print(f"Real samples in training: {len(y_train) - sum(y_train)}")

def demo_model_creation():
    """Demonstrate improved model creation"""
    print("\n=== Demo: Improved Model Creation ===")
    
    # Create detector
    detector = DeepfakeDetector()
    
    # Build model
    model = detector.build_model()
    
    # Show model info
    print(f"Model created with {model.count_params():,} parameters")
    print("Model layers:")
    for i, layer in enumerate(model.layers):
        print(f"  {i+1}. {layer.name}: {layer.__class__.__name__}")

def demo_training_options():
    """Demonstrate different training options"""
    print("\n=== Demo: Training Options ===")
    
    print("Option 1: Full dataset training")
    print("  pipeline = ImprovedTrainingPipeline(use_sample=False)")
    print("  pipeline.run_training()")
    
    print("\nOption 2: 50% dataset training (recommended for large datasets)")
    print("  pipeline = ImprovedTrainingPipeline(use_sample=True, sample_ratio=0.5)")
    print("  pipeline.run_training()")
    
    print("\nOption 3: 10% dataset training (for quick testing)")
    print("  pipeline = ImprovedTrainingPipeline(use_sample=True, sample_ratio=0.1)")
    print("  pipeline.run_training()")

def demo_prediction():
    """Demonstrate model prediction"""
    print("\n=== Demo: Model Prediction ===")
    
    # Create a sample image (random data for demonstration)
    sample_image = np.random.rand(224, 224, 3).astype(np.float32)
    
    # Create detector
    detector = DeepfakeDetector()
    
    # Build and compile model for demonstration
    model = detector.build_model()
    model = detector.compile_model(model)
    
    # Make prediction
    try:
        predicted_class, confidence, full_prediction = detector.predict(sample_image)
        print(f"Predicted class: {predicted_class} ({'Fake' if predicted_class == 1 else 'Real'})")
        print(f"Confidence: {confidence:.4f}")
        print(f"Full prediction: {full_prediction}")
    except Exception as e:
        print(f"Prediction demo failed: {e}")
        print("Note: This is expected if no trained model is loaded")

def main():
    """Main demo function"""
    print("🚀 Deepfake Detection System - Improved Version Demo")
    print("=" * 50)
    
    # Run demos
    demo_data_preprocessing()
    demo_model_creation()
    demo_training_options()
    demo_prediction()
    
    print("\n" + "=" * 50)
    print("✅ Demo completed successfully!")
    print("\nTo train the improved model, run:")
    print("  python improved_train.py")
    print("\nFor quick testing, modify the sample_ratio in improved_train.py")

if __name__ == "__main__":
    main()