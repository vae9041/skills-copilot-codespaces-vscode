<header>

<!--
  <<< Author notes: Course header >>>
  Read <https://skills.github.com/quickstart> for more information about how to build courses using this template.
  Include a 1280×640 image, course name in sentence case, and a concise description in emphasis.
  In your repository settings: enable template repository, add your 1280×640 social image, auto delete head branches.
  Next to "About", add description & tags; disable releases, packages, & environments.
  Add your open source license, GitHub uses the MIT license.
-->

# PyTorch Image Classification Neural Network

A comprehensive, production-ready image classification system built with PyTorch, featuring configurable architectures, modern training techniques, and extensive functionality for both beginners and advanced users.

## 🚀 Features

### Core Functionality
- **Flexible CNN Architecture**: Three configurable model types (simple, medium, complex)
- **Complete Training Pipeline**: End-to-end training with validation and monitoring
- **Advanced Data Processing**: Built-in transforms, augmentation, and data loading
- **Model Management**: Save, load, and resume training with checkpoints
- **Comprehensive Evaluation**: Per-class accuracy, confusion matrices, and metrics
- **Visualization**: Training progress plots and prediction visualization

### Technical Highlights
- **Modern PyTorch Practices**: Uses nn.Module, DataLoader, and modern training loops
- **Automatic Device Detection**: Seamless CPU/CUDA switching
- **Regularization Techniques**: Dropout, batch normalization, and weight decay
- **Learning Rate Scheduling**: Adaptive learning rate with StepLR
- **Data Augmentation**: Random transforms for improved generalization
- **Progress Tracking**: Real-time loss and accuracy monitoring

## 📁 Project Structure

```
├── image_classifier.py     # Main implementation
├── example_usage.py        # Comprehensive usage examples
├── requirements.txt        # Python dependencies
├── README.md              # This file
└── venv/                  # Virtual environment (if present)
```

## 🔧 Installation

1. **Clone or download the project files**

2. **Create a virtual environment (recommended)**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🎯 Quick Start

### Basic Usage

```python
from image_classifier import ImageClassifier, ImageClassifierTrainer

# Create a simple model
model = ImageClassifier(num_classes=5, model_type='medium')
trainer = ImageClassifierTrainer(model)

# Load your data (expects ImageFolder structure)
trainer.load_data('path/to/your/dataset', batch_size=32, val_split=0.2)

# Train the model
trainer.train(num_epochs=25, save_best=True, save_path='best_model.pth')

# Evaluate performance
trainer.evaluate_model()

# Make predictions
pred_class, confidence, probabilities = trainer.predict('path/to/image.jpg')
```

### Dataset Structure

Your dataset should follow the ImageFolder structure:
```
dataset/
├── class_1/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── class_2/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── ...
```

## 🏗️ Architecture Options

### Simple Model
- **Parameters**: ~25M
- **Layers**: 3 conv blocks + 2 FC layers
- **Use Case**: Small datasets, quick prototyping

### Medium Model
- **Parameters**: ~50M
- **Layers**: 4 conv blocks + 3 FC layers
- **Use Case**: Most general-purpose tasks

### Complex Model
- **Parameters**: ~100M
- **Layers**: 5 conv blocks + 4 FC layers
- **Use Case**: Large datasets, complex classification tasks

## 📊 Advanced Features

### Custom Training Configuration

```python
# Custom optimizer settings
trainer.setup_optimizer(
    optimizer_type='adam',  # or 'sgd'
    lr=0.001,
    weight_decay=1e-4
)

# Custom training loop
trainer.train(
    num_epochs=50,
    save_best=True,
    save_path='custom_model.pth'
)
```

### Model Evaluation

```python
# Comprehensive evaluation
accuracy = trainer.evaluate_model()

# Plot training history
trainer.plot_training_history()

# Make predictions with confidence
pred_class, confidence, probs = trainer.predict('test_image.jpg')
print(f"Predicted: Class {pred_class} (confidence: {confidence:.3f})")
```

### Model Persistence

```python
# Save model
trainer.save_model('my_model.pth')

# Load model
trainer.load_model('my_model.pth')
```

## 🧪 Example Scripts

### Run All Examples
```bash
python example_usage.py
```

### Individual Examples
```python
# Basic training example
python -c "from example_usage import basic_example; basic_example()"

# Model comparison
python -c "from example_usage import model_comparison_example; model_comparison_example()"

# Custom dataset example
python -c "from example_usage import custom_dataset_example; custom_dataset_example()"
```

## 🔬 Technical Details

### Model Architecture
- **Convolutional Layers**: 3x3 kernels with padding
- **Activation**: ReLU activation functions
- **Normalization**: Batch normalization after each conv layer
- **Pooling**: 2x2 max pooling for downsampling
- **Regularization**: Dropout (0.5) in classifier layers

### Training Pipeline
- **Loss Function**: Cross-entropy loss
- **Optimization**: Adam or SGD with momentum
- **Learning Rate**: Scheduled decay with StepLR
- **Validation**: Automatic train/validation split
- **Monitoring**: Real-time loss and accuracy tracking

### Data Processing
- **Input Size**: 224x224 RGB images
- **Normalization**: ImageNet statistics
- **Augmentation**: 
  - Random horizontal flip
  - Random rotation (±15°)
  - Color jitter (brightness, contrast, saturation, hue)

## 📈 Performance Tips

### For Better Results
1. **Use appropriate model size**: Simple for small datasets, complex for large ones
2. **Proper data augmentation**: Helps with generalization
3. **Learning rate scheduling**: Reduces overfitting
4. **Early stopping**: Monitor validation loss
5. **Batch size**: Balance between memory and convergence

### Troubleshooting
- **Out of memory**: Reduce batch size or use simpler model
- **Slow training**: Check device (CPU vs GPU), reduce model complexity
- **Poor accuracy**: Increase training epochs, improve data quality
- **Overfitting**: Use more regularization, reduce model complexity

## 🎨 Customization

### Custom Model Architecture
```python
class CustomImageClassifier(ImageClassifier):
    def __init__(self, num_classes):
        super().__init__(num_classes, model_type='medium')
        # Add custom layers or modify existing ones
```

### Custom Data Transforms
```python
custom_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

## 🔧 Requirements

- Python 3.7+
- PyTorch 2.0+
- torchvision 0.15+
- NumPy 1.21+
- Matplotlib 3.5+
- Pillow 9.0+

## 📝 License

This project is provided as-is for educational and research purposes.

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve the implementation.

## 📚 Additional Resources

- [PyTorch Documentation](https://pytorch.org/docs/)
- [torchvision Documentation](https://pytorch.org/vision/)
- [Image Classification Tutorial](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)

---

**Happy Training! 🎉**

</header>

<!--
  <<< Author notes: Step 1 >>>
  Choose 3-5 steps for your course.
  The first step is always the hardest, so pick something easy!
  Link to docs.github.com for further explanations.
  Encourage users to open new tabs for steps!
-->

## Step 1: Leverage Codespaces with VS Code for Copilot

_Welcome to "Develop With AI Powered Code Suggestions Using GitHub Copilot and VS Code"! :wave:_

GitHub Copilot is an AI pair programmer that helps you write code faster and with less work. It draws context from comments and code to suggest individual lines and whole functions instantly. GitHub Copilot is powered by OpenAI Codex, a generative pretrained language model created by OpenAI.

**Copilot works with many code editors including VS Code, Visual Studio, JetBrains IDE, and Neovim.**

Additionally, GitHub Copilot is trained on all languages that appear in public repositories. For each language, the quality of suggestions you receive may depend on the volume and diversity of training data for that language.

Using Copilot inside a Codespace shows just how easy it is to get up and running with GitHub's suite of [Collaborative Coding](https://github.com/features#features-collaboration) tools.

> **Note**
> This skills exercise will focus on leveraging GitHub Codespace. It is recommended that you complete the GitHub skill, [Codespaces](https://github.com/skills/code-with-codespaces), before moving forward with this exercise.

### :keyboard: Activity: Enable Copilot inside a Codespace

**We recommend opening another browser tab to work through the following activities so you can keep these instructions open for reference.**

Before you open up a codespace on a repository, you can create a development container and define specific extensions or configurations that will be used or installed in your codespace. Let's create this development container and add copilot to the list of extensions.

1. Navigating back to your **Code** tab of your repository, click the **Add file** drop-down button, and then click `Create new file`.
1. Type or paste the following in the empty text field prompt to name your file.
   ```
   .devcontainer/devcontainer.json
   ```
1. In the body of the new **.devcontainer/devcontainer.json** file, add the following content:
   ```
   {
       // Name this configuration
       "name": "Codespace for Skills!",
       "customizations": {
           "vscode": {
               "extensions": [
                   "GitHub.copilot"
               ]
           }
       }
   }
   ```
1. Select the option to **Commit directly to the `main` branch**, and then click the **Commit new file** button.
1. Navigate back to the home page of your repository by clicking the **Code** tab located at the top left of the screen.
1. Click the **Code** button located in the middle of the page.
1. Click the **Codespaces** tab on the box that pops up.
1. Click the **Create codespace on main** button.

   **Wait about 2 minutes for the codespace to spin itself up.**

1. Verify your codespace is running. The browser should contain a VS Code web-based editor and a terminal should be present such as the below:
   ![Screen Shot 2023-03-09 at 9 09 07 AM](https://user-images.githubusercontent.com/26442605/224102962-d0222578-3f10-4566-856d-8d59f28fcf2e.png)
1. The `copilot` extension should show up in the VS Code extension list. Click the extensions sidebar tab. You should see the following:
   ![Screen Shot 2023-03-09 at 9 04 13 AM](https://user-images.githubusercontent.com/26442605/224102514-7d6d2f51-f435-401d-a529-7bae3ae3e511.png)

**Wait about 60 seconds then refresh your repository landing page for the next step.**

<footer>

<!--
  <<< Author notes: Footer >>>
  Add a link to get support, GitHub status page, code of conduct, license link.
-->

---

Get help: [Post in our discussion board](https://github.com/orgs/skills/discussions/categories/code-with-copilot) &bull; [Review the GitHub status page](https://www.githubstatus.com/)

&copy; 2023 GitHub &bull; [Code of Conduct](https://www.contributor-covenant.org/version/2/1/code_of_conduct/code_of_conduct.md) &bull; [MIT License](https://gh.io/mit)

</footer>
