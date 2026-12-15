# Deep Learning & Computer Vision | Multimodal Price Prediction

> Combining structured listing features and property images for a continuous-value prediction task.

**Academic project — KeepCoding Full Stack AI program, Deep Learning and Computer Vision module.**

## Problem

Estimate Airbnb prices using both tabular attributes and listing photographs. The notebook focuses on Boston listings and investigates whether combining modalities can improve on single-input models.

## Technical approach

- Image acquisition, normalization and alignment with tabular records.
- Train, validation and test splits; missing-value handling and categorical encoding.
- Tabular neural network using dense layers (64 and 32 units), ReLU and a linear regression output.
- Image-based regression with VGG19 and transfer-learning components.
- Mean squared error, Adam optimization and early stopping for the tabular model.
- Late fusion through concatenation of individual model outputs; exploratory early/feature fusion work.

## Architecture explored

| Branch | Input | Model |
| --- | --- | --- |
| Tabular | Listing attributes | Dense neural network |
| Visual | Property photographs | VGG19-based network |
| Combined | Both modalities | Late-fusion regression head |

## Repository and execution

- [Deep learning notebook](practicadl_cv.ipynb)
- [Data directory](data/)

Open the notebook in Jupyter or Google Colab. The experiments use TensorFlow/Keras, scikit-learn, pandas, NumPy and image-processing libraries; the exploratory feature-fusion section also imports PyTorch. Image downloads and GPU availability may affect reproducibility.

## Engineering takeaways

Multimodal learning, transfer learning, data alignment and regression evaluation are directly transferable to systems that combine heterogeneous evidence, including security telemetry and document analysis.

This is an experimental academic implementation; the early-fusion exploration should not be treated as a validated production architecture. See the notebook for original results and limitations.
