#!/usr/bin/env python3
"""
Example usage of the ImageClassifier neural network

This file demonstrates various ways to use the image classification system:
- Basic training with sample data
- Using different model architectures
- Loading and using pre-trained models
- Making predictions on new images
- Evaluating model performance
"""

import torch
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from image_classifier import ImageClassifier, ImageClassifierTrainer, create_sample_dataset

def basic_example():
    """
    Basic example: Create a simple model and train it
    """
    print("="*60)
    print("BASIC EXAMPLE: Simple Image Classification")
    print("="*60)
    
    # Create sample dataset
    data_path = "basic_dataset"
    create_sample_dataset(data_path, num_classes=4, samples_per_class=30)
    
    # Initialize simple model
    model = ImageClassifier(num_classes=4, model_type='simple')
    trainer = ImageClassifierTrainer(model)
    
    # Load data
    trainer.load_data(data_path, batch_size=8, val_split=0.3)
    
    # Setup optimizer
    trainer.setup_optimizer(optimizer_type='adam', lr=0.001)
    
    # Train model
    print("\nTraining simple model...")
    trainer.train(num_epochs=3, save_best=True, save_path='simple_model.pth')
    
    # Evaluate
    trainer.evaluate_model()
    
    print("Basic example completed!\n")

def medium_complexity_example():
    """
    Medium complexity example: Train a more complex model
    """
    print("="*60)
    print("MEDIUM COMPLEXITY EXAMPLE: Advanced Training")
    print("="*60)
    
    # Create larger dataset
    data_path = "medium_dataset"
    create_sample_dataset(data_path, num_classes=6, samples_per_class=50)
    
    # Initialize medium model
    model = ImageClassifier(num_classes=6, model_type='medium')
    trainer = ImageClassifierTrainer(model)
    
    # Load data with different batch size
    trainer.load_data(data_path, batch_size=16, val_split=0.2)
    
    # Setup SGD optimizer
    trainer.setup_optimizer(optimizer_type='sgd', lr=0.01, weight_decay=1e-4)
    
    # Train model
    print("\nTraining medium complexity model...")
    trainer.train(num_epochs=8, save_best=True, save_path='medium_model.pth')
    
    # Plot training history
    trainer.plot_training_history()
    
    # Evaluate
    trainer.evaluate_model()
    
    print("Medium complexity example completed!\n")

def complex_model_example():
    """
    Complex model example: Using the most advanced architecture
    """
    print("="*60)
    print("COMPLEX MODEL EXAMPLE: Advanced Architecture")
    print("="*60)
    
    # Create complex dataset
    data_path = "complex_dataset"
    create_sample_dataset(data_path, num_classes=8, samples_per_class=40)
    
    # Initialize complex model
    model = ImageClassifier(num_classes=8, model_type='complex')
    trainer = ImageClassifierTrainer(model)
    
    # Load data
    trainer.load_data(data_path, batch_size=12, val_split=0.25)
    
    # Setup optimizer with different parameters
    trainer.setup_optimizer(optimizer_type='adam', lr=0.0005, weight_decay=1e-3)
    
    # Train model
    print("\nTraining complex model...")
    trainer.train(num_epochs=6, save_best=True, save_path='complex_model.pth')
    
    # Plot training history
    trainer.plot_training_history()
    
    # Evaluate
    trainer.evaluate_model()
    
    print("Complex model example completed!\n")

def load_and_predict_example():
    """
    Example of loading a pre-trained model and making predictions
    """
    print("="*60)
    print("LOAD AND PREDICT EXAMPLE")
    print("="*60)
    
    # Check if we have a saved model
    model_path = 'medium_model.pth'
    if not os.path.exists(model_path):
        print("No saved model found. Running medium complexity example first...")
        medium_complexity_example()
    
    # Load the saved model
    model = ImageClassifier(num_classes=6, model_type='medium')  # Must match saved model
    trainer = ImageClassifierTrainer(model)
    trainer.load_model(model_path)
    
    # Create some test images
    test_data_path = "test_images"
    create_sample_dataset(test_data_path, num_classes=6, samples_per_class=5)
    
    # Make predictions on test images
    print("\nMaking predictions on test images...")
    
    # Get the first few images from each class
    for class_idx in range(3):  # Test first 3 classes
        class_name = f'class_{class_idx}'
        class_path = os.path.join(test_data_path, class_name)
        
        # Get first image from this class
        image_files = os.listdir(class_path)
        if image_files:
            image_path = os.path.join(class_path, image_files[0])
            
            # Make prediction
            pred_class, confidence, probabilities = trainer.predict(image_path)
            
            print(f"Image: {image_path}")
            print(f"  True class: {class_name}")
            print(f"  Predicted class: class_{pred_class}")
            print(f"  Confidence: {confidence:.3f}")
            print(f"  All probabilities: {probabilities}")
            print()
    
    print("Load and predict example completed!\n")

def custom_dataset_example():
    """
    Example of working with custom dataset structure
    """
    print("="*60)
    print("CUSTOM DATASET EXAMPLE")
    print("="*60)
    
    # Create custom dataset with meaningful class names
    custom_data_path = "custom_dataset"
    class_names = ['dogs', 'cats', 'birds', 'fish']
    
    # Create directories and sample images
    os.makedirs(custom_data_path, exist_ok=True)
    
    for class_name in class_names:
        class_path = os.path.join(custom_data_path, class_name)
        os.makedirs(class_path, exist_ok=True)
        
        # Create sample images with different characteristics for each class
        for i in range(25):
            if class_name == 'dogs':
                # Brown-ish images for dogs
                image_array = np.random.randint(100, 200, (224, 224, 3), dtype=np.uint8)
                image_array[:, :, 0] = np.random.randint(120, 180, (224, 224))  # More red
            elif class_name == 'cats':
                # Gray-ish images for cats
                gray_val = np.random.randint(80, 160, (224, 224))
                image_array = np.stack([gray_val, gray_val, gray_val], axis=2)
            elif class_name == 'birds':
                # Bright/colorful images for birds
                image_array = np.random.randint(150, 255, (224, 224, 3), dtype=np.uint8)
            else:  # fish
                # Blue-ish images for fish
                image_array = np.random.randint(50, 150, (224, 224, 3), dtype=np.uint8)
                image_array[:, :, 2] = np.random.randint(120, 220, (224, 224))  # More blue
            
            image = Image.fromarray(image_array)
            image_path = os.path.join(class_path, f'{class_name}_{i:03d}.png')
            image.save(image_path)
    
    print(f"Custom dataset created with classes: {class_names}")
    
    # Train model on custom dataset
    model = ImageClassifier(num_classes=len(class_names), model_type='medium')
    trainer = ImageClassifierTrainer(model)
    
    # Load custom data
    trainer.load_data(custom_data_path, batch_size=8, val_split=0.2)
    
    # Train
    print("\nTraining on custom dataset...")
    trainer.train(num_epochs=5, save_best=True, save_path='custom_model.pth')
    
    # Evaluate
    trainer.evaluate_model()
    
    print("Custom dataset example completed!\n")

def model_comparison_example():
    """
    Compare different model architectures
    """
    print("="*60)
    print("MODEL COMPARISON EXAMPLE")
    print("="*60)
    
    # Create common dataset
    data_path = "comparison_dataset"
    create_sample_dataset(data_path, num_classes=3, samples_per_class=40)
    
    model_types = ['simple', 'medium', 'complex']
    results = {}
    
    for model_type in model_types:
        print(f"\nTraining {model_type} model...")
        
        # Initialize model
        model = ImageClassifier(num_classes=3, model_type=model_type)
        trainer = ImageClassifierTrainer(model)
        
        # Load data
        trainer.load_data(data_path, batch_size=8, val_split=0.2)
        
        # Train
        trainer.train(num_epochs=3, save_best=True, save_path=f'{model_type}_comparison.pth')
        
        # Evaluate
        accuracy = trainer.evaluate_model()
        results[model_type] = accuracy
        
        print(f"{model_type.capitalize()} model accuracy: {accuracy:.2f}%")
    
    # Print comparison
    print("\n" + "="*40)
    print("MODEL COMPARISON RESULTS")
    print("="*40)
    for model_type, accuracy in results.items():
        print(f"{model_type.capitalize()} model: {accuracy:.2f}%")
    
    # Find best model
    best_model = max(results, key=results.get)
    print(f"\nBest performing model: {best_model} ({results[best_model]:.2f}%)")
    
    print("Model comparison example completed!\n")

def transfer_learning_example():
    """
    Example of using a pre-trained model for transfer learning
    """
    print("="*60)
    print("TRANSFER LEARNING EXAMPLE")
    print("="*60)
    
    # Create new dataset with different classes
    new_data_path = "transfer_dataset"
    create_sample_dataset(new_data_path, num_classes=5, samples_per_class=20)
    
    # First, train a base model
    print("Training base model...")
    base_model = ImageClassifier(num_classes=3, model_type='medium')
    base_trainer = ImageClassifierTrainer(base_model)
    
    # Create base dataset
    base_data_path = "base_dataset"
    create_sample_dataset(base_data_path, num_classes=3, samples_per_class=30)
    
    # Train base model
    base_trainer.load_data(base_data_path, batch_size=8, val_split=0.2)
    base_trainer.train(num_epochs=5, save_best=True, save_path='base_model.pth')
    
    # Now use transfer learning
    print("\nUsing transfer learning for new task...")
    
    # Create new model with more classes
    new_model = ImageClassifier(num_classes=5, model_type='medium')
    new_trainer = ImageClassifierTrainer(new_model)
    
    # Load the base model weights for feature extraction layers
    # (In practice, you'd load and freeze certain layers)
    print("Note: In a real scenario, you would load pre-trained weights")
    print("and freeze the feature extraction layers, then fine-tune the classifier.")
    
    # Train new model
    new_trainer.load_data(new_data_path, batch_size=8, val_split=0.2)
    new_trainer.setup_optimizer(optimizer_type='adam', lr=0.0001)  # Lower learning rate
    new_trainer.train(num_epochs=5, save_best=True, save_path='transfer_model.pth')
    
    # Evaluate
    new_trainer.evaluate_model()
    
    print("Transfer learning example completed!\n")

def main():
    """
    Run all examples
    """
    print("PyTorch Image Classification Examples")
    print("=" * 80)
    
    # Check if PyTorch is available
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print()
    
    # Run examples
    try:
        basic_example()
        medium_complexity_example()
        complex_model_example()
        load_and_predict_example()
        custom_dataset_example()
        model_comparison_example()
        transfer_learning_example()
        
        print("="*60)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY!")
        print("="*60)
        
    except Exception as e:
        print(f"Error running examples: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()