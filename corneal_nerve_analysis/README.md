# Corneal Nerve Analysis

This directory contains the code for the Corneal Nerve Analysis pipeline. This pipeline uses a Vision Transformer or ConvNeXt backbone with a UNet model for segmentation to analyze Corneal Confocal Microscopy (CCM) images.

**Note:** The model architecture has been implemented using `Unet` instead of `Unet++` due to a technical incompatibility between the `Unet++` decoder and the `ConvNeXt` encoder in the `segmentation-models-pytorch` library.

The script `create_model.py` defines the model architecture. The next steps will be to implement data loading, training, and inference scripts.
