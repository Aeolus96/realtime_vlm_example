# Simple VLM Webcam Example

A beginner-friendly Python script that captures real-time video from your webcam and analyzes frames using Vision Language Models (VLM). Choose between **LFM2-VL** or **Qwen2.5-VL** models.

## Table of Contents

1. [What This Does](#what-this-does)
2. [Understanding the Code](#understanding-the-code)
3. [System Requirements](#system-requirements)
4. [Installation Guide](#installation-guide)
5. [Running the Script](#running-the-script)
6. [Learning Resources](#learning-resources)

## What This Does

1. Opens your webcam and displays the live video feed
2. Waits for you to press the **SPACE** key to analyze the current frame
3. Uses a Vision Language Model to describe what it sees in the image
4. Prints the analysis result to the console
5. Returns to the webcam feed for the next frame

## Understanding the Code

### Main Components

- **`VisionModel` (Abstract Base Class)**: Defines the interface that all models must follow
  - `load()`: Downloads and initializes the model
  - `analyze(image_path, prompt)`: Analyzes an image with the given prompt

- **`LFM2VLModel`**: Implementation for LiquidAI's LFM2-VL 1.6B model
  - ⭐ **Recommended for beginners** - Lightweight and runs on CPU
  - Lighter weight (1.6B parameters)
  - Faster inference
  - Works well on laptops without powerful GPUs

- **`Qwen2VLModel`**: Implementation for Alibaba's Qwen2.5-VL 3B model
  - More advanced understanding
  - Larger model (3B parameters)
  - Better quality results
  - **Supports both GPU and CPU**: Automatically falls back to CPU if GPU is not available

- **`main()`**: Handles webcam capture and user interaction
  - Simple loop: capture → display → (on SPACE) analyze

## System Requirements

### Minimum Requirements (CPU-Only)

| Component | Requirement |
|-----------|-------------|
| **OS** | Windows 11 or Ubuntu 24.04 |
| **Webcam** | Any USB webcam or built-in camera |
| **RAM** | 8GB minimum, 16GB recommended |
| **Storage** | ~8GB for models (they download automatically) |
| **Internet** | Required for first run (model download) |
| **Python** | Version 3.10 or later |

### For GPU Acceleration (Optional)

If you want faster inference on **Qwen2.5-VL**, you'll need:

| Component | Requirement |
|-----------|-------------|
| **GPU** | NVIDIA GPU with at least 8GB VRAM |
| **CUDA** | Version 12.1 or later |
| **cuDNN** | Version 9.0 or later |

## Installation Guide

### Step 1: Install Miniconda

Miniconda is a lightweight version of Anaconda that helps manage Python environments.

Visit [Miniconda Download Page](https://www.anaconda.com/docs/getting-started/miniconda/install) and follow the `Basic install instructions` to download and install Miniconda for your system.

## **Windows 11 Instructions** (scroll down for Ubuntu instructions)

### Step 2: Create a Python Environment

A virtual environment keeps your project dependencies separate from your system Python.

1. Open **Anaconda Prompt** (search for "Anaconda" in Windows)
2. Create a new environment:

   ```cmd
   conda create -n vlm_env python=3.11
   ```

3. When prompted, type `y` and press Enter
4. Activate the environment:

   ```cmd
   conda activate vlm_env
   ```

   You should see `(vlm_env)` at the beginning of your Anaconda prompt.

### Step 3: Install PyTorch (CPU-Only)

1. Visit the [PyTorch Official Installation Page](https://pytorch.org/get-started/locally/)
2. Select these options:
   - **PyTorch Build**: Stable (default)
   - **Your OS**: Windows
   - **Package**: pip
   - **Language**: Python
   - **Compute Platform**: CPU (default)
3. Copy the command shown (should look like `pip install torch torchvision torchaudio --index-url ...`)
4. Paste and run it in your Anaconda Prompt (make sure `(vlm_env)` is shown)
5. Wait for installation to complete

### Step 4: Install Other Required Packages

While still in your Anaconda Prompt with `(vlm_env)` activated, run:

```cmd
pip install transformers opencv-python accelerate qwen-vl-utils bitsandbytes
```

This installs:

- `transformers`: Library for loading VLM models
- `opencv-python`: For webcam capture and display
- `accelerate`: Optimizes model loading
- `qwen-vl-utils`: Utilities for Qwen model
- `bitsandbytes`: Optional, for 8-bit quantization on Qwen model

### Step 5: Verify Installation

In your Anaconda Prompt, run:

```cmd
python -c "import torch, cv2, transformers; print('✓ All imports successful')"
```

If you see `✓ All imports successful`, you're ready to run the script!

If you see errors:

- Make sure `(vlm_env)` is shown in your Anaconda prompt
- Run `pip install <package_name>` again for any missing packages

## **Ubuntu 24.04 Installation**

### Step 2: Create a Python Environment (Ubuntu)

1. In terminal, create a new environment:

   ```bash
   conda create -n vlm_env python=3.11
   ```

2. When prompted, type `y` and press Enter
3. Activate the environment:

   ```bash
   conda activate vlm_env
   ```

   You should see `(vlm_env)` at the beginning of your prompt.

### Step 3: Install PyTorch (Ubuntu)

1. Visit the [PyTorch Official Installation Page](https://pytorch.org/get-started/locally/)
2. Select these options:
   - **PyTorch Build**: Stable (default)
   - **Your OS**: Linux
   - **Package**: pip
   - **Language**: Python
   - **Compute Platform**: CPU (default)
3. Copy the command shown (should look like `pip3 install torch ...`)
4. Paste and run it in your terminal (make sure `(vlm_env)` is shown)
5. Wait for installation to complete

### Step 4: Install Other Required Packages (Ubuntu)

In terminal with `(vlm_env)` activated, run:

```bash
pip install transformers opencv-python accelerate qwen-vl-utils
```

### Step 5: Install OpenGL Support (Ubuntu)

Ubuntu needs an additional library for webcam display:

```bash
sudo apt-get install libgl1-mesa-glx
```

Enter your password when prompted

### Step 6: Verify Installation (Ubuntu)

```bash
python -c "import torch, cv2, transformers; print('✓ All imports successful')"
```

If you see `✓ All imports successful`, you're ready!

If you see errors:

- Make sure `(vlm_env)` is shown in your prompt
- Run `pip install <package_name>` again for any missing packages

## Optional: GPU Acceleration with CUDA (Advanced)

> **Note**: CUDA setup is complex and optional. Start with CPU-only, and only set up CUDA if you need faster performance.

1. Visit [NVIDIA CUDA 12.8 Downloads](https://developer.nvidia.com/cuda-12-8-1-download-archive)
2. Select based on your system:
   1. **Windows 11**:
      - **OS**: Windows
      - **Architecture**: x86_64
      - **Version**: Windows 11
      - **Installer Type**: exe (local)
   2. **Ubuntu 24.04**:
      - **OS**: Linux
      - **Architecture**: x86_64
      - **Distribution**: Ubuntu
      - **Version**: 24.04
      - **Installer Type**: deb (network)
3. Download and run the installer
4. Follow the installation wizard
5. After CUDA is installed, reinstall PyTorch with CUDA support:
   - Go back to [PyTorch Installation Page](https://pytorch.org/get-started/locally/)
   - Select **Compute Platform**: CUDA 12.8 (or your installed version)
   - Copy and run the command in Command Prompt or Terminal

## Running the Script

### 1. Activate Your Environment

**On Windows 11 (Command Prompt):**

```cmd
conda activate vlm_env
```

**On Ubuntu 24.04 (Terminal):**

```bash
conda activate vlm_env
```

You should see `(vlm_env)` at the start of your prompt.

### 2. Select a Model

Open `unified_vlm_webcam.py` with a text editor and find the model selection section:

```python
# To use LFM2-VL (recommended for beginners):
model = LFM2VLModel()
# model = Qwen2VLModel()

# To use Qwen2.5-VL instead (requires CUDA for speed):
# model = LFM2VLModel()
model = Qwen2VLModel()
```

Save the file after making your selection.

### 3. Run the Script

**On Windows 11 (Anaconda Prompt):**

```cmd
python unified_vlm_webcam.py
```

**On Ubuntu 24.04 (Terminal):**

```bash
python unified_vlm_webcam.py
```

You'll see:

- Model loading progress (first run takes 2-3 minutes to download the model)
- Webcam opening confirmation
- A window showing your live webcam feed

### 4. Interact with the Script

> **IMPORTANT**: The camera window needs to be the active window (clicked on) for the input to work properly.

| Key | Action |
|-----|--------|
| **SPACE** | Analyze the current frame |
| **Q** | Quit the application |

**What happens when you press SPACE:**

- The current frame is saved temporarily
- The model analyzes it (takes 5-30 seconds depending on the model and CPU)
- Results are printed to the console
- You return to the webcam feed

### Example Output

```bash
Loading LFM2-VL...
✓ LFM2-VL loaded successfully

Opening webcam...
✓ Webcam opened

Instructions:
- Press SPACE to analyze the current frame
- Press 'Q' to quit

[Processing]
Result: Red hexagon sign, text says "STOP", white border
```

## Model Comparison

| Feature | LFM2-VL | Qwen2.5-VL |
|---------|---------|-----------|
| **Parameters** | 1.6B | 3B |
| **Speed (CPU)** | ⚡ Fast (5-10s) | 🐌 Slow (30-60s) |
| **Speed (GPU)** | ⚡ Very Fast (1-3s) | ⚡ Fast (3-10s) |
| **RAM Usage** | 4GB | 8GB+ |
| **VRAM Usage** | 2-4GB | 6-8GB |
| **Quality** | Good | Excellent |
| **CPU/GPU Support** | CPU and GPU | CPU (auto-fallback) and GPU |
| **Best For** | CPU usage, quick analysis | Detailed analysis (GPU recommended for speed) |

For advanced users, browse [available pre-trained models](https://huggingface.co/models?pipeline_tag=image-text-to-text&library=transformers,pytorch&sort=trending) for other models.

## Tips for Better Results

1. **Good lighting**: Models work best in well-lit, bright environments
2. **Clear subjects**: Keep the object you want analyzed in sharp focus
3. **Steady camera**: Use a tripod or stable surface to reduce blur
4. **Modify the prompt**: Edit `ANALYSIS_PROMPT` in the script for different types of analysis
   - Instead of analyzing signs, ask about: people, buildings, weather, food, etc.
5. **Be patient**: First run takes time to download the model

## Learning Resources

### Official Documentation

- **[HuggingFace Transformers](https://huggingface.co/docs/transformers/)**: Complete guide to the library we use
- **[PyTorch Official Docs](https://pytorch.org/docs/stable/index.html)**: Deep learning framework documentation
- **[OpenCV Docs](https://docs.opencv.org/)**: Computer vision library documentation

### Model Cards

- **[LFM2-VL Model](https://huggingface.co/LiquidAI/LFM2-VL-1.6B)**: Details about the LFM2 model
- **[Qwen2.5-VL Model](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)**: Details about the Qwen model

### Library Tutorials

- **[PyTorch Beginner Tutorial](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html)**: Learn the basics
- **[Vision Transformers](https://huggingface.co/docs/transformers/tasks/image_classification)**: Understanding how vision models work

## License

This code is released under the [MIT License](https://opensource.org/licenses/MIT).

This example code is provided as-is for educational purposes.
