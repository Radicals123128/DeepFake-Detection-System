"""
Deepfake Detection Model Architecture
Uses EfficientNet with attention mechanisms and ensemble techniques
"""

import tensorflow as tf
from tensorflow.keras import layers, models, applications
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np
import config

class AttentionModule(layers.Layer):
    """Spatial Attention Module for focusing on important regions"""
    
    def __init__(self, **kwargs):
        super(AttentionModule, self).__init__(**kwargs)
    
    def build(self, input_shape):
        self.conv1 = layers.Conv2D(1, kernel_size=7, padding='same', activation='sigmoid')
        super(AttentionModule, self).build(input_shape)
    
    def call(self, inputs):
        attention = self.conv1(inputs)
        return inputs * attention
    
    def get_config(self):
        return super(AttentionModule, self).get_config()

class DeepfakeDetector:
    def __init__(self):
        self.input_size = config.MODEL_CONFIG["input_size"]
        self.model = None
    
    def create_base_model(self):
        """Create a improved CNN base model"""
        
        # Create a more robust CNN model
        model = tf.keras.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(512, (3, 3), activation='relu'),
            layers.BatchNormalization(),
        ])
        
        return model
    
    def build_model(self):
        """Build the complete deepfake detection model with improvements"""
        
        # Create base model
        base_model = self.create_base_model()
        
        # Add custom head for binary classification
        model = tf.keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.1),
            layers.Dense(config.MODEL_CONFIG["num_classes"], activation='softmax')
        ])
        
        return model
    
    def compile_model(self, model):
        """Compile the model with optimizer and loss function"""
        # Simplified metrics to avoid shape issues
        model.compile(
            optimizer=Adam(learning_rate=config.MODEL_CONFIG["learning_rate"]),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def get_callbacks(self):
        """Get training callbacks"""
        
        callbacks = [
            EarlyStopping(
                monitor=config.TRAINING_CONFIG["monitor"],
                patience=config.TRAINING_CONFIG["early_stopping_patience"],
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=config.TRAINING_CONFIG["reduce_lr_patience"],
                min_lr=1e-7
            ),
            ModelCheckpoint(
                filepath=f"{config.PATHS['model_save_path']}best_model.h5",
                monitor=config.TRAINING_CONFIG["monitor"],
                save_best_only=config.TRAINING_CONFIG["save_best_only"],
                save_weights_only=False
            )
        ]
        
        return callbacks
    
    def train_model(self, train_gen, val_gen, steps_per_epoch, validation_steps):
        """Train the deepfake detection model"""
        
        print("Building model...")
        self.model = self.build_model()
        self.model = self.compile_model(self.model)
        
        print("Model Summary:")
        self.model.summary()
        
        print("Starting training...")
        
        # Get callbacks
        callbacks = self.get_callbacks()
        
        # Train the model
        history = self.model.fit(
            train_gen(config.MODEL_CONFIG["batch_size"]),
            steps_per_epoch=steps_per_epoch,
            epochs=config.MODEL_CONFIG["epochs"],
            validation_data=val_gen(config.MODEL_CONFIG["batch_size"]),
            validation_steps=validation_steps,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def predict(self, image):
        """Make prediction on a single image"""
        if self.model is None:
            raise ValueError("Model not loaded. Please train or load a model first.")
        
        # Preprocess image
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Make prediction
        prediction = self.model.predict(image)
        predicted_class = np.argmax(prediction[0])
        confidence = np.max(prediction[0])
        
        return predicted_class, confidence, prediction[0]
    
    def load_model(self, model_path):
        """Load a trained model"""
        self.model = tf.keras.models.load_model(model_path, custom_objects={'AttentionModule': AttentionModule})
        print(f"Model loaded from {model_path}")
    
    def save_model(self, model_path):
        """Save the trained model"""
        if self.model is not None:
            self.model.save(model_path)
            print(f"Model saved to {model_path}")
        else:
            print("No model to save")

class EnsembleDetector:
    """Ensemble of multiple models for better performance"""
    
    def __init__(self, model_paths):
        self.models = []
        for path in model_paths:
            detector = DeepfakeDetector()
            detector.load_model(path)
            self.models.append(detector)
    
    def predict_ensemble(self, image):
        """Make ensemble prediction"""
        predictions = []
        confidences = []
        
        for model in self.models:
            pred_class, confidence, full_pred = model.predict(image)
            predictions.append(full_pred)
            confidences.append(confidence)
        
        # Average predictions
        ensemble_pred = np.mean(predictions, axis=0)
        predicted_class = np.argmax(ensemble_pred)
        confidence = np.max(ensemble_pred)
        
        return predicted_class, confidence, ensemble_pred