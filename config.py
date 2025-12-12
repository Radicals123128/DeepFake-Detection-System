"""
Configuration file for Deepfake Detection System
"""

import os

# Dataset Configuration
DATASET_PATH = "Dataset/Train"
FAKE_PATH = os.path.join(DATASET_PATH, "Fake")
REAL_PATH = os.path.join(DATASET_PATH, "Real")  # We'll need to create this

# Model Configuration
MODEL_CONFIG = {
    "input_size": (224, 224),
    "batch_size": 16,  # Reduced batch size for testing
    "epochs": 5,  # Reduced epochs for testing
    "learning_rate": 0.0001,  # Reduced learning rate for fine-tuning
    "validation_split": 0.2,
    "model_name": "efficientnet_b0",
    "pretrained": True,
    "num_classes": 2
}

# Training Configuration
TRAINING_CONFIG = {
    "early_stopping_patience": 10,
    "reduce_lr_patience": 5,
    "save_best_only": True,
    "monitor": "val_accuracy"
}

# Paths Configuration
PATHS = {
    "model_save_path": "models/",
    "logs_path": "logs/",
    "results_path": "results/",
    "uploads_path": "uploads/",
    "static_path": "static/",
    "templates_path": "templates/"
}

# Create directories if they don't exist
for path in PATHS.values():
    os.makedirs(path, exist_ok=True)

# Flask Configuration
FLASK_CONFIG = {
    "DEBUG": True,
    "UPLOAD_FOLDER": PATHS["uploads_path"],
    "MAX_CONTENT_LENGTH": 16 * 1024 * 1024,  # 16MB max file size
    "ALLOWED_EXTENSIONS": {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
}