# Adaptive Neuromodulation System - Rapid Prototyping

This repository contains the initial software scaffolding for the Adaptive Neuromodulation System, a project aimed at developing a non-invasive, AI-driven therapeutic platform for Painful Diabetic Neuropathy (DPN).

This codebase represents the first phase of rapid prototyping, with a focus on establishing the foundational components for the three core software workstreams.

## Current Status

The project is organized into three main directories, each corresponding to a parallel development task:

### 1. rPPG-to-HRV Pipeline (`rppg_hrv_pipeline/`)

-   **Status:** Functional Prototype
-   **Description:** This module contains a Python script that can process a video file to extract a raw photoplethysmography (PPG) signal and compute a full suite of Heart Rate Variability (HRV) metrics.
-   **Next Steps:**
    -   Validate the pipeline's accuracy against established public datasets (e.g., UBFC-rPPG, PURE).
    -   Benchmark the latency and power consumption of the model for on-device feasibility.

### 2. Corneal Nerve Analysis (`corneal_nerve_analysis/`)

-   **Status:** Foundational Scaffolding
-   **Description:** This module contains a script that defines the deep learning model architecture (UNet with a ConvNeXt backbone) for analyzing Corneal Confocal Microscopy (CCM) images.
-   **Next Steps:**
    -   Implement a data loading and preprocessing pipeline for the public CORN dataset.
    -   Build and implement a training loop to train the segmentation model.
    -   Develop an inference script to quantify Corneal Nerve Fiber Density (CNFD) from new images.

### 3. Control Policy Simulation (`control_policy_simulation/`)

-   **Status:** Functional Prototype (Simplified Environment)
-   **Description:** This module contains a working simulation of a contextual bandit agent learning to make therapeutic decisions in a simplified `gymnasium` environment that mimics a patient's state.
-   **Next Steps:**
    -   Integrate the reinforcement learning agent with the FDA-accepted UVA/Padova Type 1 Diabetes Mellitus Simulator (T1DMS) for realistic *in-silico* trials.
    -   Evolve the agent from a simple contextual bandit to a more advanced Constrained Policy Optimization (CPO) algorithm.

### 4. User Interface (`main_app.py`)

-   **Status:** Functional Prototype
-   **Description:** A simple desktop application built with PySide6 that provides a graphical interface for the `rppg_hrv_pipeline`. It allows a user to select a video, run the analysis, and view the HRV metrics and a plot of the PPG signal.
-   **Next Steps:**
    -   Integrate the other pipelines into the UI as they become more mature.
    -   Enhance the UI with more advanced data visualization and user feedback features.

## Getting Started

1.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    pip install -r rppg_hrv_pipeline/requirements.txt
    pip install -r corneal_nerve_analysis/requirements.txt
    pip install -r control_policy_simulation/requirements.txt
    pip install git+https://github.com/cadene/pretrained-models.pytorch.git
    ```
2.  **Run the UI:**
    ```bash
    python main_app.py
    ```
