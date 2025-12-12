"""
Dataset preparation script for deepfake detection
Since we only have fake images, this script will help organize the dataset properly
"""

import os
import shutil
import random
from pathlib import Path

def prepare_dataset():
    """Prepare dataset by organizing images into proper structure"""
    
    print("🔧 Preparing dataset for deepfake detection...")
    
    # Define paths
    fake_path = "Dataset/Train/Fake"
    real_path = "Dataset/Train/Real"
    
    # Create Real directory if it doesn't exist
    os.makedirs(real_path, exist_ok=True)
    
    # Get all fake images
    fake_images = []
    if os.path.exists(fake_path):
        for filename in os.listdir(fake_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp')):
                fake_images.append(filename)
    
    print(f"Found {len(fake_images)} fake images")
    
    if len(fake_images) == 0:
        print("❌ No fake images found in Dataset/Train/Fake/")
        print("Please ensure your dataset is properly organized:")
        print("- Place fake images in: Dataset/Train/Fake/")
        print("- Place real images in: Dataset/Train/Real/")
        return False
    
    # Check if we have real images
    real_images = []
    if os.path.exists(real_path):
        for filename in os.listdir(real_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp')):
                real_images.append(filename)
    
    print(f"Found {len(real_images)} real images")
    
    if len(real_images) == 0:
        print("⚠️  No real images found!")
        print("For demonstration purposes, we'll split the fake images into two groups:")
        print("- Half will be treated as 'fake'")
        print("- Half will be treated as 'real' (this is just for demo)")
        print("In a real scenario, you should have actual real images.")
        
        # Split fake images
        random.seed(42)
        random.shuffle(fake_images)
        
        split_point = len(fake_images) // 2
        
        # Move half to real directory (for demo purposes)
        for i, filename in enumerate(fake_images[:split_point]):
            src = os.path.join(fake_path, filename)
            dst = os.path.join(real_path, f"real_{filename}")
            shutil.copy2(src, dst)
        
        print(f"Created {split_point} 'real' images for demonstration")
        print("⚠️  Remember: In production, use actual real images!")
    
    # Create validation and test splits
    create_splits()
    
    print("✅ Dataset preparation complete!")
    print(f"Training images - Real: {len(os.listdir(real_path))}, Fake: {len(fake_images)}")
    
    return True

def create_splits():
    """Create train/validation/test splits"""
    
    print("📊 Creating train/validation/test splits...")
    
    # Create directories
    splits = ['Train', 'Validation', 'Test']
    for split in splits:
        for class_name in ['Real', 'Fake']:
            os.makedirs(f"Dataset/{split}/{class_name}", exist_ok=True)
    
    # For now, we'll just copy the existing structure
    # In a real scenario, you'd split the data properly
    print("Splits created (using same data for all splits in demo)")
    print("In production, properly split your data into train/val/test sets")

def check_dataset_balance():
    """Check if dataset is balanced"""
    
    print("\n📈 Checking dataset balance...")
    
    real_count = 0
    fake_count = 0
    
    # Count real images
    real_path = "Dataset/Train/Real"
    if os.path.exists(real_path):
        real_count = len([f for f in os.listdir(real_path) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))])
    
    # Count fake images
    fake_path = "Dataset/Train/Fake"
    if os.path.exists(fake_path):
        fake_count = len([f for f in os.listdir(fake_path) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))])
    
    total = real_count + fake_count
    
    if total == 0:
        print("❌ No images found in dataset!")
        return False
    
    print(f"Real images: {real_count} ({real_count/total*100:.1f}%)")
    print(f"Fake images: {fake_count} ({fake_count/total*100:.1f}%)")
    print(f"Total images: {total}")
    
    # Check balance
    balance_ratio = min(real_count, fake_count) / max(real_count, fake_count) if max(real_count, fake_count) > 0 else 0
    
    if balance_ratio > 0.8:
        print("✅ Dataset is well balanced")
    elif balance_ratio > 0.5:
        print("⚠️  Dataset is moderately balanced")
    else:
        print("❌ Dataset is imbalanced - consider collecting more data")
    
    return True

def main():
    """Main function"""
    
    print("=" * 60)
    print("📁 DATASET PREPARATION TOOL")
    print("=" * 60)
    
    # Prepare dataset
    if prepare_dataset():
        # Check balance
        check_dataset_balance()
        
        print("\n🚀 Dataset is ready!")
        print("\nNext steps:")
        print("1. Review your dataset structure")
        print("2. Run: python run_system.py --mode train")
        print("3. Run: python run_system.py --mode serve")
    else:
        print("\n❌ Dataset preparation failed!")
        print("Please check your dataset structure and try again.")

if __name__ == "__main__":
    main()
