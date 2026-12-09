# Arabic-Indic Handwritten Digit Recognition

An AI-powered application that recognizes handwritten Arabic-Indic digits (٠١٢٣٤٥٦٧٨٩) from uploaded images or live camera input.

The project uses Computer Vision and Deep Learning to detect, segment, and classify handwritten digits, then combines individual predictions to recognize complete numbers.

## Project Features

- Recognizes Arabic-Indic handwritten digits from 0 to 9.
- Supports image upload.
- Supports live camera input.
- Segments multiple digits from a single image.
- Predicts each digit individually.
- Combines predictions into a complete number.
- Supports two deep learning models:
  - Custom Convolutional Neural Network (CNN)
  - MobileNetV2 (Transfer Learning)
- Provides a performance comparison dashboard.

## Technologies Used

- Python
- PyTorch
- Torchvision
- OpenCV
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Hugging Face Datasets

## Dataset

The project uses the MADBase (Modified Arabic Digits Database) dataset.

Dataset source:
https://huggingface.co/datasets/MagedSaeed/MADBase

Dataset details:

- Training samples: 59,999
- Testing samples: 9,999
- Total images: 69,998
- Image size: 28 × 28 pixels
- Number of classes: 10

The training dataset is divided into training and validation subsets using an 80/20 split.

## Deep Learning Models

### 1. Custom CNN

A convolutional neural network designed specifically for handwritten digit classification.

### 2. MobileNetV2

A pretrained MobileNetV2 model using Transfer Learning. Its feature extraction layers are frozen, and the final classification layer is adapted to recognize 10 digit classes.

## Model Evaluation

The following results were obtained using the held-out test dataset.

| Metric               | Custom CNN | MobileNetV2 |
| -------------------- | ---------: | ----------: |
| Test Accuracy        |     98.99% |      98.70% |
| Test Loss            |     0.0470 |      0.0449 |
| Training Time        | 213.44 sec | 1406.21 sec |
| Model Size           |    1.61 MB |     8.77 MB |
| Total Parameters     |    421,642 |   2,236,682 |
| Trainable Parameters |    421,642 |      12,810 |

### Real-World Evaluation

Both models were also tested on 30 handwritten digit images written by one person.

| Model       | Correct Predictions | Accuracy |
| ----------- | ------------------: | -------: |
| Custom CNN  |             30 / 30 |     100% |
| MobileNetV2 |             30 / 30 |     100% |

Note: The real-world evaluation uses a small sample from one person. Further testing with handwriting from multiple people is needed to assess generalization.

Inference time was measured using different input resolutions (28×28 for Custom CNN and 224×224 for MobileNetV2), so it should not be treated as a perfectly controlled comparison.

## Project Structure

```text
Arabic-Indic-Digit-Recognition/
│
├── app.py
├── pages/
│   └── 1_Evaluation_Dashboard.py
│
├── models/
│   ├── custom_cnn.py
│   └── mobilenetv2.py
│
├── training/
│   ├── dataset.py
│   ├── train.py
│   ├── mobilenet_dataset.py
│   ├── train_mobilenet.py
│   └── compare_models.py
│
├── preprocessing/
│
├── segmentation/
│   ├── image_processing.py
│   └── segment_number.py
│
├── inference/
│   └── predict.py
│
├── real_world_test/
│   ├── images/
│   ├── results/
│   ├── segment_images.py
│   └── predict_real_world.py
│
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/ahmedwalidCS/Arabic-Indic-Digit-Recognition.git
```

### 2. Navigate to the Project Directory

```bash
cd Arabic-Indic-Digit-Recognition
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

Install the required libraries:

```bash
pip install torch torchvision opencv-python streamlit numpy pandas matplotlib datasets pillow
```

For GPU acceleration, install a PyTorch build compatible with your NVIDIA GPU and CUDA environment. Refer to the official PyTorch installation guide.

## Training

Train the Custom CNN:

```bash
python -m training.train
```

Train MobileNetV2:

```bash
python -m training.train_mobilenet
```

The trained model weights are saved in the `models/` directory.

## Run the Application

Start the Streamlit application:

```bash
python -m streamlit run app.py
```

The application will open in your browser.

You can then:

1. Select a model.
2. Upload an image or take a photo.
3. Run digit recognition.
4. View individual predictions and the final recognized number.
5. Open the Evaluation Dashboard to compare model performance.

## Future Improvements

- Collect handwritten samples from more people.
- Improve segmentation for connected and overlapping digits.
- Test the models on more diverse real-world images.
- Improve recognition under different lighting conditions.
- Evaluate model performance on a larger real-world dataset.

## Author

**Ahmed Walid**

Computer Science Student | AI & Cybersecurity Enthusiast

GitHub: https://github.com/ahmedwalidCS
