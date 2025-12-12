"""
Improved training pipeline for deepfake detection model
Incorporates transfer learning, better data augmentation, and optimized hyperparameters
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from data_preprocessing import DataPreprocessor
from model import DeepfakeDetector
import config

class ImprovedTrainingPipeline:
    def __init__(self, use_sample=False, sample_ratio=0.5):
        self.preprocessor = DataPreprocessor()
        self.detector = DeepfakeDetector()
        self.history = None
        self.use_sample = use_sample
        self.sample_ratio = sample_ratio
    
    def run_training(self):
        """Run the complete training pipeline with improvements"""
        
        print("=== Improved Deepfake Detection Training Pipeline ===")
        
        # Step 1: Create dataset
        print("\n1. Creating dataset...")
        X_train, X_val, y_train, y_val = self.preprocessor.create_dataset(
            use_sample=self.use_sample, 
            sample_ratio=self.sample_ratio
        )
        
        # Step 2: Create data generators
        print("\n2. Creating data generators...")
        train_gen, val_gen = self.preprocessor.create_generators(X_train, X_val, y_train, y_val)
        
        # Step 3: Calculate steps
        steps_per_epoch = max(1, len(X_train) // config.MODEL_CONFIG["batch_size"])
        validation_steps = max(1, len(X_val) // config.MODEL_CONFIG["batch_size"])
        
        print(f"Steps per epoch: {steps_per_epoch}")
        print(f"Validation steps: {validation_steps}")
        
        # Step 4: Train model
        print("\n3. Training model...")
        self.history = self.detector.train_model(
            train_gen, val_gen, 
            steps_per_epoch, validation_steps
        )
        
        # Step 5: Evaluate model
        print("\n4. Evaluating model...")
        self.evaluate_model(val_gen, validation_steps)
        
        # Step 6: Plot training history
        print("\n5. Plotting training history...")
        self.plot_training_history()
        
        # Step 7: Save model
        print("\n6. Saving model...")
        self.detector.save_model(f"{config.PATHS['model_save_path']}deepfake_detector_improved.h5")
        
        print("\n=== Training Complete ===")
        
        return self.history
    
    def evaluate_model(self, val_gen, validation_steps):
        """Evaluate the trained model"""
        
        # Get validation predictions
        y_true = []
        y_pred = []
        
        print("Generating predictions...")
        val_generator = val_gen(config.MODEL_CONFIG["batch_size"])
        for i in range(min(validation_steps, 50)):  # Limit evaluation for speed
            try:
                batch_x, batch_y = next(val_generator)
                predictions = self.detector.model.predict(batch_x, verbose=0)
                y_true.extend(batch_y)
                y_pred.extend(np.argmax(predictions, axis=1))
            except Exception as e:
                print(f"Error in evaluation batch {i}: {e}")
                continue
        
        if len(y_true) == 0 or len(y_pred) == 0:
            print("No predictions generated for evaluation")
            return 0.0
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=['Real', 'Fake']))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        self.plot_confusion_matrix(cm)
        
        # Calculate accuracy
        accuracy = np.mean(np.array(y_true) == np.array(y_pred))
        print(f"\nValidation Accuracy: {accuracy:.4f}")
        
        return accuracy
    
    def plot_training_history(self):
        """Plot training history"""
        
        if self.history is None:
            print("No training history available")
            return
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training History', fontsize=16)
        
        # Plot accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot precision
        if 'precision' in self.history.history:
            axes[1, 0].plot(self.history.history['precision'], label='Training Precision')
            axes[1, 0].plot(self.history.history['val_precision'], label='Validation Precision')
            axes[1, 0].set_title('Model Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Plot recall
        if 'recall' in self.history.history:
            axes[1, 1].plot(self.history.history['recall'], label='Training Recall')
            axes[1, 1].plot(self.history.history['val_recall'], label='Validation Recall')
            axes[1, 1].set_title('Model Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(f"{config.PATHS['results_path']}improved_training_history.png", dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, cm):
        """Plot confusion matrix"""
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Real', 'Fake'], 
                   yticklabels=['Real', 'Fake'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(f"{config.PATHS['results_path']}improved_confusion_matrix.png", dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """Main training function"""
    
    # Create training pipeline with sample data (50% of dataset)
    pipeline = ImprovedTrainingPipeline(use_sample=True, sample_ratio=0.5)
    
    # Run training
    history = pipeline.run_training()
    
    print("Training completed successfully!")
    print(f"Model saved to: {config.PATHS['model_save_path']}")
    print(f"Results saved to: {config.PATHS['results_path']}")

if __name__ == "__main__":
    main()