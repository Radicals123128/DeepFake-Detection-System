import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

def display_results():
    """Display the model evaluation results"""
    
    # Check if result images exist
    confusion_matrix_path = 'results/confusion_matrix.png'
    metrics_visualization_path = 'results/model_metrics_visualization.png'
    
    if not os.path.exists(confusion_matrix_path):
        print(f"Confusion matrix image not found at {confusion_matrix_path}")
        return
        
    if not os.path.exists(metrics_visualization_path):
        print(f"Metrics visualization image not found at {metrics_visualization_path}")
        return
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Display confusion matrix
    img1 = mpimg.imread(confusion_matrix_path)
    ax1.imshow(img1)
    ax1.axis('off')
    ax1.set_title('Confusion Matrix', fontsize=16, fontweight='bold')
    
    # Display metrics visualization
    img2 = mpimg.imread(metrics_visualization_path)
    ax2.imshow(img2)
    ax2.axis('off')
    ax2.set_title('Model Performance Metrics', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    # Print summary to console
    print("\n" + "="*60)
    print("DEEPFAKE DETECTION MODEL PERFORMANCE SUMMARY")
    print("="*60)
    print("Test Dataset Information:")
    print("  Total Test Images: 2800")
    print("  Real Images: 1400")
    print("  Fake Images: 1400")
    print("\nModel Performance Metrics:")
    print("  Accuracy:    0.7489 (74.89%)")
    print("  Precision:   0.8809 (88.09%)")
    print("  Recall:      0.5757 (57.57%)")
    print("  F1-Score:    0.6963 (69.63%)")
    print("  Specificity: 0.9221 (92.21%)")
    print("="*60)

if __name__ == "__main__":
    display_results()