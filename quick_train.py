"""
Quick training script for deepfake detection
Uses a smaller dataset for faster training
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from sklearn.model_selection import train_test_split
import cv2
import config

def load_sample_images(num_samples=1000):
    """Load a small sample of images for quick training"""
    
    print(f"Loading {num_samples} samples for quick training...")
    
    fake_images = []
    real_images = []
    
    # Load fake images
    fake_path = config.FAKE_PATH
    if os.path.exists(fake_path):
        fake_files = [f for f in os.listdir(fake_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
        
        # Take a sample
        sample_size = min(num_samples // 2, len(fake_files))
        fake_files = fake_files[:sample_size]
        
        for filename in fake_files:
            img_path = os.path.join(fake_path, filename)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (224, 224))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                fake_images.append(img)
    
    # Load real images
    real_path = config.REAL_PATH
    if os.path.exists(real_path):
        real_files = [f for f in os.listdir(real_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
        
        # Take a sample
        sample_size = min(num_samples // 2, len(real_files))
        real_files = real_files[:sample_size]
        
        for filename in real_files:
            img_path = os.path.join(real_path, filename)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (224, 224))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                real_images.append(img)
    
    print(f"Loaded {len(fake_images)} fake images and {len(real_images)} real images")
    
    return fake_images, real_images

def create_model():
    """Create an EfficientNetB0 model with transfer learning"""
    
    # Load pre-trained EfficientNetB0 without top layers
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Add custom classification head
    model = tf.keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(2, activation='softmax')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def main():
    """Main training function"""
    
    print("=== Quick Deepfake Detection Training ===")
    
    # Load sample data
    fake_images, real_images = load_sample_images(1000)
    
    if len(fake_images) == 0 or len(real_images) == 0:
        print("❌ No images found! Please check your dataset.")
        return
    
    # Prepare data
    X = np.array(fake_images + real_images)
    y = np.array([1] * len(fake_images) + [0] * len(real_images))
    
    # Normalize images
    X = X.astype(np.float32) / 255.0
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    
    # Create model
    model = create_model()
    
    print("Model Summary:")
    model.summary()
    
    # Train model
    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        batch_size=32,
        epochs=10,
        validation_data=(X_val, y_val),
        verbose=1
    )
    
    # Save model
    model_path = f"{config.PATHS['model_save_path']}best_model.h5"
    model.save(model_path)
    print(f"\n✅ Model saved to: {model_path}")
    
    # Evaluate model
    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"\nValidation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    
    print("\n🎉 Training completed successfully!")
    print("You can now use the Flask app to test the model.")

if __name__ == "__main__":
    main()
