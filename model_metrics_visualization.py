import matplotlib.pyplot as plt
import numpy as np
import os

def create_metrics_visualization():
    """Create a visualization of the model metrics"""
    
    # Model metrics from the evaluation
    accuracy = 0.7489
    precision = 0.8809
    recall = 0.5757
    f1_score = 0.6963
    specificity = 0.9221
    
    # Test set information
    total_test_samples = 2800
    real_samples = 1400
    fake_samples = 1400
    
    # Create figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Deepfake Detection Model Performance Metrics', fontsize=16, fontweight='bold')
    
    # 1. Bar chart for main metrics
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Specificity']
    values = [accuracy, precision, recall, f1_score, specificity]
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']
    
    bars = ax1.bar(metrics, values, color=colors)
    ax1.set_ylim(0, 1)
    ax1.set_ylabel('Score')
    ax1.set_title('Model Performance Metrics')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.4f} ({value*100:.2f}%)', ha='center', va='bottom')
    
    # 2. Confusion Matrix Heatmap
    # Values from the evaluation
    cm = np.array([[1291, 109], [594, 806]])
    
    im = ax2.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax2.figure.colorbar(im, ax=ax2)
    ax2.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
    ax2.set_title('Confusion Matrix')
    ax2.set_ylabel('True Label')
    ax2.set_xlabel('Predicted Label')
    
    # Add text annotations
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax2.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2. else "black")
    
    # Add counts below the heatmap
    ax2.text(0, 2, f'True Negatives: {cm[0,0]}', ha='center', va='center')
    ax2.text(1, 2, f'False Positives: {cm[0,1]}', ha='center', va='center')
    ax2.text(0, -1, f'False Negatives: {cm[1,0]}', ha='center', va='center')
    ax2.text(1, -1, f'True Positives: {cm[1,1]}', ha='center', va='center')
    
    # 3. Test Dataset Composition
    labels = ['Real Images', 'Fake Images']
    sizes = [real_samples, fake_samples]
    colors_pie = ['#34A0A4', '#76C893']
    
    ax3.pie(sizes, labels=labels, colors=colors_pie, autopct='%1.1f%%', startangle=90)
    ax3.set_title(f'Test Dataset Composition\n(Total: {total_test_samples} images)')
    
    # 4. Metrics Comparison Radar Chart
    metrics_normalized = [accuracy, precision, recall, f1_score, specificity]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    metrics_closed = metrics_normalized + [metrics_normalized[0]]
    angles_closed = angles + [angles[0]]
    
    ax4.plot(angles_closed, metrics_closed, 'o-', linewidth=2, color='#5E60CE')
    ax4.fill(angles_closed, metrics_closed, alpha=0.25, color='#5E60CE')
    ax4.set_xticks(angles)
    ax4.set_xticklabels(metrics)
    ax4.set_ylim(0, 1)
    ax4.set_title('Metrics Comparison (Radar Chart)')
    ax4.grid(True)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save the visualization
    output_path = 'results/model_metrics_visualization.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved as '{output_path}'")
    
    # Show the plot
    plt.show()
    
    # Print summary
    print("\n" + "="*50)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*50)
    print(f"Total Test Images: {total_test_samples}")
    print(f"Real Images: {real_samples}")
    print(f"Fake Images: {fake_samples}")
    print("-"*30)
    print(f"Accuracy:    {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision:   {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall:      {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1-Score:    {f1_score:.4f} ({f1_score*100:.2f}%)")
    print(f"Specificity: {specificity:.4f} ({specificity*100:.2f}%)")
    print("="*50)

if __name__ == "__main__":
    create_metrics_visualization()