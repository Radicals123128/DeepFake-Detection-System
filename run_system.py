"""
Main script to run the complete deepfake detection system
"""

import os
import sys
import argparse

# Create directory structure function (simplified version to avoid cv2 import)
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

def main():
    """Main function to run the system"""
    
    parser = argparse.ArgumentParser(description='Deepfake Detection System')
    parser.add_argument('--mode', choices=['train', 'serve', 'setup'], default='serve',
                       help='Mode to run: train (train model), serve (start web app), setup (setup directories)')
    parser.add_argument('--port', type=int, default=5000, help='Port for web server')
    parser.add_argument('--host', default='0.0.0.0', help='Host for web server')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🔍 DEEPFAKE DETECTION SYSTEM")
    print("=" * 60)
    
    # Setup directories
    print("\n📁 Setting up directories...")
    create_directory_structure()
    
    if args.mode == 'setup':
        print("\n✅ Setup complete! Directories created.")
        print("\nNext steps:")
        print("1. Place your dataset in Dataset/Train/")
        print("2. Run: python run_system.py --mode train")
        print("3. Run: python run_system.py --mode serve")
        return
    
    elif args.mode == 'train':
        print("\n🚀 Starting training process...")
        try:
            from train import main as train_main
            train_main()
        except ImportError as e:
            print(f"❌ Error importing training modules: {e}")
            print("Make sure all dependencies are installed: pip install -r requirements.txt")
            return
        except Exception as e:
            print(f"❌ Training failed: {e}")
            return
    
    elif args.mode == 'serve':
        print("\n🌐 Starting web server...")
        
        # Check if model exists
        model_path = "models/best_model.h5"
        if not os.path.exists(model_path):
            print(f"⚠️  Warning: Model not found at {model_path}")
            print("Please train the model first: python run_system.py --mode train")
            print("Starting server anyway (will show error when trying to predict)...")
        
        try:
            from app import app
            print(f"🚀 Server starting at http://{args.host}:{args.port}")
            print("Press Ctrl+C to stop the server")
            app.run(host=args.host, port=args.port, debug=False)
        except ImportError as e:
            print(f"❌ Error importing Flask app: {e}")
            print("Make sure Flask is installed: pip install flask")
            return
        except Exception as e:
            print(f"❌ Server failed to start: {e}")
            return
    
    print("\n✅ Operation completed successfully!")

if __name__ == "__main__":
    main()