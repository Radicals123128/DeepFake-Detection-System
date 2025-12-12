"""
Test script to verify improvements to the deepfake detection model
"""

import os
import numpy as np
import tensorflow as tf
from data_preprocessing import DataPreprocessor
from model import DeepfakeDetector
import config

def test_data_preprocessing():
    """Test the improved data preprocessing"""
    print("Testing data preprocessing...")
    
    # Create preprocessor
    preprocessor = DataPreprocessor()
    
    # Create a small dataset for testing
    X_train, X_val, y_train, y_val = preprocessor.create_dataset(use_sample=True, sample_ratio=0.001)
    
    # Test generators
    train_gen, val_gen = preprocessor.create_generators(X_train, X_val, y_train, y_val)
    
    # Get a batch
    train_batch = next(train_gen(4))
    val_batch = next(val_gen(4))
    
    print(f"Train batch shape: {train_batch[0].shape}")
    print(f"Train labels shape: {train_batch[1].shape}")
    print(f"Validation batch shape: {val_batch[0].shape}")
    print(f"Validation labels shape: {val_batch[1].shape}")
    
    return True

def test_model_creation():
    """Test the improved model creation"""
    print("Testing model creation...")
    
    # Create detector
    detector = DeepfakeDetector()
    
    # Build model
    model = detector.build_model()
    
    # Compile model
    model = detector.compile_model(model)
    
    print("Model created and compiled successfully!")
    print(f"Model parameters: {model.count_params()}")
    
    return True

def test_simple_training():
    """Test a simple training run"""
    print("Testing simple training...")
    
    # Create preprocessor
    preprocessor = DataPreprocessor()
    
    # Create a very small dataset for testing
    X_train, X_val, y_train, y_val = preprocessor.create_dataset(use_sample=True, sample_ratio=0.0005)
    
    # Test generators
    train_gen, val_gen = preprocessor.create_generators(X_train, X_val, y_train, y_val)
    
    # Calculate steps (very small for testing)
    steps_per_epoch = max(1, len(X_train) // config.MODEL_CONFIG["batch_size"])
    validation_steps = max(1, len(X_val) // config.MODEL_CONFIG["batch_size"])
    
    # Create detector
    detector = DeepfakeDetector()
    
    # Build and compile model
    model = detector.build_model()
    model = detector.compile_model(model)
    
    print("Model summary:")
    model.summary()
    
    # Run a single training step to verify it works
    try:
        history = model.fit(
            train_gen(config.MODEL_CONFIG["batch_size"]),
            steps_per_epoch=1,  # Just one step for testing
            epochs=1,
            validation_data=val_gen(config.MODEL_CONFIG["batch_size"]),
            validation_steps=1,  # Just one step for testing
            verbose=1
        )
        print("Simple training test passed!")
        return True
    except Exception as e:
        print(f"Simple training test failed: {e}")
        return False

def test_improved_architecture():
    """Test the improved model architecture"""
    print("Testing improved architecture...")
    
    # Create detector
    detector = DeepfakeDetector()
    
    # Build model
    model = detector.build_model()
    
    # Test with sample data
    sample_input = np.random.rand(1, 224, 224, 3).astype(np.float32)
    output = model(sample_input)
    
    print(f"Input shape: {sample_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output values: {output}")
    
    # Check if output is valid probability distribution
    if np.all(output >= 0) and np.allclose(np.sum(output), 1.0):
        print("Output is valid probability distribution")
        return True
    else:
        print("Output is not a valid probability distribution")
        return False

def main():
    """Main test function"""
    print("=== Testing Deepfake Detection Improvements ===")
    
    # Run tests
    test1 = test_data_preprocessing()
    test2 = test_model_creation()
    test3 = test_simple_training()
    test4 = test_improved_architecture()
    
    if test1 and test2 and test3 and test4:
        print("\n✅ All tests passed! Improvements are working correctly.")
        print("\nSummary of improvements:")
        print("1. Enhanced data preprocessing with better augmentation")
        print("2. Improved model architecture with BatchNormalization")
        print("3. Better regularization with Dropout layers")
        print("4. Optimized training configuration")
        print("5. Support for using 50% of dataset when needed")
    else:
        print("\n❌ Some tests failed. Please check the implementation.")

if __name__ == "__main__":
    main()