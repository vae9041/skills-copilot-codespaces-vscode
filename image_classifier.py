import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, random_split
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import json
import warnings
warnings.filterwarnings('ignore')

class ImageClassifier(nn.Module):
    def __init__(self, num_classes, model_type='medium', input_size=(224, 224)):
        """
        Initialize Image Classifier with configurable architecture
        
        Args:
            num_classes (int): Number of classes for classification
            model_type (str): Type of model - 'simple', 'medium', or 'complex'
            input_size (tuple): Input image size (height, width)
        """
        super(ImageClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.model_type = model_type
        self.input_size = input_size
        
        # Define architectures based on model type
        if model_type == 'simple':
            self.features = nn.Sequential(
                # First conv block
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                # Second conv block
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                # Third conv block
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )
            
            # Calculate feature size after conv layers
            with torch.no_grad():
                dummy_input = torch.randn(1, 3, *input_size)
                features_out = self.features(dummy_input)
                feature_size = features_out.view(1, -1).size(1)
            
            self.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(feature_size, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(256, num_classes)
            )
            
        elif model_type == 'medium':
            self.features = nn.Sequential(
                # First conv block
                nn.Conv2d(3, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                # Second conv block
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                # Third conv block
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                # Fourth conv block
                nn.Conv2d(256, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )
            
            # Calculate feature size after conv layers
            with torch.no_grad():
                dummy_input = torch.randn(1, 3, *input_size)
                features_out = self.features(dummy_input)
                feature_size = features_out.view(1, -1).size(1)
            
            self.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(feature_size, 1024),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(1024, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(512, num_classes)
            )
            
        elif model_type == 'complex':
            self.features = nn.Sequential(
                # First conv block
                nn.Conv2d(3, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                # Second conv block
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                # Third conv block
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                # Fourth conv block
                nn.Conv2d(256, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                
                # Fifth conv block
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )
            
            # Calculate feature size after conv layers
            with torch.no_grad():
                dummy_input = torch.randn(1, 3, *input_size)
                features_out = self.features(dummy_input)
                feature_size = features_out.view(1, -1).size(1)
            
            self.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(feature_size, 2048),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(2048, 1024),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(1024, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(512, num_classes)
            )
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def forward(self, x):
        """Forward pass through the network"""
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.classifier(x)
        return x

class ImageClassifierTrainer:
    def __init__(self, model, device=None):
        """
        Initialize trainer for image classification
        
        Args:
            model: ImageClassifier model
            device: Device to run training on (auto-detected if None)
        """
        self.model = model
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Initialize training components
        self.optimizer = None
        self.scheduler = None
        self.criterion = nn.CrossEntropyLoss()
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
        print(f"Training on device: {self.device}")
    
    def setup_optimizer(self, optimizer_type='adam', lr=0.001, weight_decay=1e-4):
        """Setup optimizer and scheduler"""
        if optimizer_type.lower() == 'adam':
            self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_type.lower() == 'sgd':
            self.optimizer = optim.SGD(self.model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer type: {optimizer_type}")
        
        # Learning rate scheduler
        self.scheduler = StepLR(self.optimizer, step_size=10, gamma=0.1)
    
    def get_transforms(self, train=True):
        """Get data transforms for training or validation"""
        if train:
            return transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    
    def load_data(self, data_path, batch_size=32, val_split=0.2):
        """
        Load and prepare data for training
        
        Args:
            data_path: Path to dataset directory
            batch_size: Batch size for training
            val_split: Fraction of data to use for validation
        """
        # Load full dataset
        full_dataset = datasets.ImageFolder(
            root=data_path,
            transform=self.get_transforms(train=True)
        )
        
        # Split into train and validation
        total_size = len(full_dataset)
        val_size = int(total_size * val_split)
        train_size = total_size - val_size
        
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        # Apply different transforms to validation set
        val_dataset.dataset.transform = self.get_transforms(train=False)
        
        # Create data loaders
        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
        self.val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        
        self.class_names = full_dataset.classes
        self.num_classes = len(self.class_names)
        
        print(f"Dataset loaded:")
        print(f"  Total samples: {total_size}")
        print(f"  Training samples: {train_size}")
        print(f"  Validation samples: {val_size}")
        print(f"  Classes: {self.class_names}")
        
        return self.train_loader, self.val_loader
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(self.train_loader):
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Print progress
            if batch_idx % 100 == 0:
                print(f'Batch {batch_idx}/{len(self.train_loader)}, '
                      f'Loss: {loss.item():.4f}, '
                      f'Acc: {100 * correct / total:.2f}%')
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_loss = running_loss / len(self.val_loader)
        val_acc = 100 * correct / total
        
        return val_loss, val_acc
    
    def train(self, num_epochs=25, save_best=True, save_path='best_model.pth'):
        """
        Train the model
        
        Args:
            num_epochs: Number of epochs to train
            save_best: Whether to save the best model
            save_path: Path to save the best model
        """
        if self.optimizer is None:
            self.setup_optimizer()
        
        best_val_acc = 0.0
        
        print(f"Starting training for {num_epochs} epochs...")
        print("-" * 60)
        
        for epoch in range(num_epochs):
            print(f'\nEpoch {epoch + 1}/{num_epochs}')
            print('-' * 40)
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.validate()
            
            # Update learning rate
            self.scheduler.step()
            
            # Save metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            # Print epoch results
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            
            # Save best model
            if save_best and val_acc > best_val_acc:
                best_val_acc = val_acc
                self.save_model(save_path)
                print(f'New best model saved with validation accuracy: {best_val_acc:.2f}%')
        
        print(f'\nTraining completed! Best validation accuracy: {best_val_acc:.2f}%')
        
        return self.train_losses, self.val_losses, self.train_accuracies, self.val_accuracies
    
    def predict(self, image_path):
        """Make prediction on a single image"""
        self.model.eval()
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        transform = self.get_transforms(train=False)
        image_tensor = transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
        
        predicted_class = predicted.item()
        confidence = probabilities[0][predicted_class].item()
        
        return predicted_class, confidence, probabilities[0].cpu().numpy()
    
    def evaluate_model(self, test_loader=None):
        """Evaluate model performance"""
        if test_loader is None:
            test_loader = self.val_loader
        
        self.model.eval()
        correct = 0
        total = 0
        class_correct = list(0. for i in range(self.num_classes))
        class_total = list(0. for i in range(self.num_classes))
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # Per-class accuracy
                c = (predicted == labels).squeeze()
                for i in range(labels.size(0)):
                    label = labels[i]
                    class_correct[label] += c[i].item()
                    class_total[label] += 1
        
        overall_accuracy = 100 * correct / total
        
        print(f'Overall Test Accuracy: {overall_accuracy:.2f}%')
        print('\nPer-class accuracy:')
        for i in range(self.num_classes):
            if class_total[i] > 0:
                acc = 100 * class_correct[i] / class_total[i]
                print(f'  {self.class_names[i]}: {acc:.2f}%')
        
        return overall_accuracy
    
    def plot_training_history(self):
        """Plot training history"""
        epochs = range(1, len(self.train_losses) + 1)
        
        plt.figure(figsize=(15, 5))
        
        # Plot losses
        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.train_losses, 'b-', label='Training Loss')
        plt.plot(epochs, self.val_losses, 'r-', label='Validation Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        # Plot accuracies
        plt.subplot(1, 2, 2)
        plt.plot(epochs, self.train_accuracies, 'b-', label='Training Accuracy')
        plt.plot(epochs, self.val_accuracies, 'r-', label='Validation Accuracy')
        plt.title('Training and Validation Accuracy')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def save_model(self, path):
        """Save model checkpoint"""
        try:
            checkpoint = {
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
                'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                'num_classes': self.model.num_classes,
                'model_type': self.model.model_type,
                'input_size': self.model.input_size,
                'class_names': getattr(self, 'class_names', None),
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'train_accuracies': self.train_accuracies,
                'val_accuracies': self.val_accuracies,
            }
            torch.save(checkpoint, path)
            print(f"Model saved to {path}")
        except Exception as e:
            print(f"Error saving model: {e}")
    
    def load_model(self, path):
        """Load model checkpoint"""
        try:
            checkpoint = torch.load(path, map_location=self.device)
            
            self.model.load_state_dict(checkpoint['model_state_dict'])
            
            if self.optimizer and 'optimizer_state_dict' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            if self.scheduler and 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            # Load training history
            self.train_losses = checkpoint.get('train_losses', [])
            self.val_losses = checkpoint.get('val_losses', [])
            self.train_accuracies = checkpoint.get('train_accuracies', [])
            self.val_accuracies = checkpoint.get('val_accuracies', [])
            self.class_names = checkpoint.get('class_names', None)
            
            print(f"Model loaded from {path}")
            
        except Exception as e:
            print(f"Error loading model: {e}")

def create_sample_dataset(data_path, num_classes=5, samples_per_class=100):
    """Create a sample dataset for testing"""
    import os
    import numpy as np
    from PIL import Image
    
    os.makedirs(data_path, exist_ok=True)
    
    class_names = [f'class_{i}' for i in range(num_classes)]
    
    for class_name in class_names:
        class_path = os.path.join(data_path, class_name)
        os.makedirs(class_path, exist_ok=True)
        
        for i in range(samples_per_class):
            # Generate random image
            image_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            image = Image.fromarray(image_array)
            
            # Save image
            image_path = os.path.join(class_path, f'{class_name}_{i:03d}.png')
            image.save(image_path)
    
    print(f"Sample dataset created at {data_path}")
    print(f"Classes: {class_names}")
    print(f"Samples per class: {samples_per_class}")

if __name__ == "__main__":
    # Example usage
    print("Image Classification Neural Network")
    print("=" * 50)
    
    # Create sample dataset
    data_path = "sample_dataset"
    create_sample_dataset(data_path, num_classes=3, samples_per_class=50)
    
    # Initialize model
    model = ImageClassifier(num_classes=3, model_type='medium')
    trainer = ImageClassifierTrainer(model)
    
    # Load data
    trainer.load_data(data_path, batch_size=16, val_split=0.2)
    
    # Train model
    trainer.train(num_epochs=5, save_best=True, save_path='sample_model.pth')
    
    # Plot training history
    trainer.plot_training_history()
    
    # Evaluate model
    trainer.evaluate_model()
    
    print("\nTraining completed successfully!")