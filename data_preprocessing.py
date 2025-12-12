import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import config

class DataPreprocessor:
    def __init__(self):
        self.input_size = config.MODEL_CONFIG["input_size"]
        self.setup_augmentation()
    
    def setup_augmentation(self):
        """Setup data augmentation pipeline"""
        self.train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            vertical_flip=False,
            fill_mode='nearest',
            brightness_range=[0.8, 1.2]
        )
        
        self.val_datagen = ImageDataGenerator(rescale=1./255)
    
    def load_and_preprocess_image(self, image_path, is_training=True):
        """Load and preprocess a single image"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                return None
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize image
            image = cv2.resize(image, (self.input_size[0], self.input_size[1]))
            
            # Normalize
            image = image.astype(np.float32) / 255.0
            
            return image
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            return None
    
    def create_dataset(self, use_sample=False, sample_ratio=0.5):
        """Create dataset from available images"""
        print("Creating dataset...")
        
        # Get all fake images
        fake_images = []
        if os.path.exists(config.FAKE_PATH):
            fake_files = [f for f in os.listdir(config.FAKE_PATH) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
            
            # Use only a sample if requested
            if use_sample:
                sample_size = max(100, int(len(fake_files) * sample_ratio))  # Minimum 100 samples
                fake_files = fake_files[:sample_size]
                print(f"Using sample of {sample_size} fake images")
            
            for filename in fake_files:
                fake_images.append(os.path.join(config.FAKE_PATH, filename))
        
        # Get all real images
        real_images = []
        if os.path.exists(config.REAL_PATH):
            real_files = [f for f in os.listdir(config.REAL_PATH) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
            
            # Use only a sample if requested
            if use_sample:
                sample_size = max(100, int(len(real_files) * sample_ratio))  # Minimum 100 samples
                real_files = real_files[:sample_size]
                print(f"Using sample of {sample_size} real images")
            
            for filename in real_files:
                real_images.append(os.path.join(config.REAL_PATH, filename))
        
        print(f"Found {len(fake_images)} fake images")
        print(f"Found {len(real_images)} real images")
        
        # Balance the dataset
        min_count = min(len(fake_images), len(real_images))
        fake_images = fake_images[:min_count]
        real_images = real_images[:min_count]
        
        # Create labels
        fake_labels = [1] * len(fake_images)  # 1 for fake
        real_labels = [0] * len(real_images)  # 0 for real
        
        # Combine data
        all_images = fake_images + real_images
        all_labels = fake_labels + real_labels
        
        # Shuffle data
        combined = list(zip(all_images, all_labels))
        np.random.shuffle(combined)
        all_images, all_labels = zip(*combined)
        all_images, all_labels = list(all_images), list(all_labels)
        
        # Create train/validation split
        X_train, X_val, y_train, y_val = train_test_split(
            all_images, all_labels, 
            test_size=config.MODEL_CONFIG["validation_split"], 
            random_state=42,
            stratify=all_labels
        )
        
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Fake samples in train: {sum(y_train)}")
        print(f"Real samples in train: {len(y_train) - sum(y_train)}")
        
        return X_train, X_val, y_train, y_val
    
    def create_generators(self, X_train, X_val, y_train, y_val):
        """Create data generators for training"""
        
        def train_generator(batch_size):
            while True:
                # Get random indices for the batch
                indices = np.random.choice(len(X_train), min(batch_size, len(X_train)), replace=False)
                batch_paths = [X_train[i] for i in indices]
                batch_labels = [y_train[i] for i in indices]
                
                batch_images = []
                batch_labels_filtered = []
                
                for path, label in zip(batch_paths, batch_labels):
                    img = self.load_and_preprocess_image(path, is_training=True)
                    if img is not None:
                        batch_images.append(img)
                        batch_labels_filtered.append(label)
                
                if len(batch_images) > 0:
                    yield np.array(batch_images), np.array(batch_labels_filtered)
                else:
                    # Return a small dummy batch to avoid errors
                    dummy_img = np.random.rand(1, 224, 224, 3).astype(np.float32)
                    dummy_label = np.array([0])
                    yield dummy_img, dummy_label
        
        def val_generator(batch_size):
            while True:
                # Get random indices for the batch
                indices = np.random.choice(len(X_val), min(batch_size, len(X_val)), replace=False)
                batch_paths = [X_val[i] for i in indices]
                batch_labels = [y_val[i] for i in indices]
                
                batch_images = []
                batch_labels_filtered = []
                
                for path, label in zip(batch_paths, batch_labels):
                    img = self.load_and_preprocess_image(path, is_training=False)
                    if img is not None:
                        batch_images.append(img)
                        batch_labels_filtered.append(label)
                
                if len(batch_images) > 0:
                    yield np.array(batch_images), np.array(batch_labels_filtered)
                else:
                    # Return a small dummy batch to avoid errors
                    dummy_img = np.random.rand(1, 224, 224, 3).astype(np.float32)
                    dummy_label = np.array([0])
                    yield dummy_img, dummy_label
        
        return train_generator, val_generator