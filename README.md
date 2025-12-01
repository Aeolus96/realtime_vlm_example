# Simple VLM Webcam Example

A beginner-friendly Python script that captures real-time video from your webcam and analyzes frames using Vision Language Models (VLM). Choose between **LFM2-VL** or **Qwen2.5-VL** models.

## What This Does

1. Opens your webcam and displays the live video feed
2. Waits for you to press the **SPACE** key to analyze the current frame
3. Uses a Vision Language Model to describe what it sees in the image
4. Prints the analysis result to the console
5. Returns to the webcam feed for the next frame

## Code Structure

### Main Components

- **`VisionModel` (Abstract Base Class)**: Defines the interface that all models must follow
  - `load()`: Downloads and initializes the model
  - `analyze(image_path, prompt)`: Analyzes an image with the given prompt

- **`LFM2VLModel`**: Implementation for LiquidAI's LFM2-VL 1.6B model
  - Lighter weight, faster inference
  - Good for real-time applications

- **`Qwen2VLModel`**: Implementation for Alibaba's Qwen2.5-VL 3B model
  - More capable, better understanding
  - Requires CUDA GPU

- **`main()`**: Handles webcam capture and user interaction
  - Simple loop: capture → display → (on SPACE) analyze

## Setup Instructions

### Prerequisites

- Linux or macOS with a webcam
- NVIDIA GPU (for Qwen model; LFM2-VL can run on CPU)
- Python 3.10 or later
- Conda (recommended) or pip

### Step 1: Create the Conda Environment

If you already have the `transformers_env` environment, activate it:

```bash
conda activate transformers_env
```

Otherwise, create a new environment with required packages:

```bash
conda create -n vlm_env python=3.11 pytorch::pytorch pytorch::torchvision pytorch::torchaudio -c pytorch
conda activate vlm_env
```

### Step 2: Install Required Packages

```bash
pip install transformers opencv-python accelerate bitsandbytes qwen-vl-utils
```

**Package Breakdown:**
- `transformers`: HuggingFace library for loading VLM models
- `opencv-python`: For webcam capture and image display
- `accelerate`: Optimizes model loading and inference
- `bitsandbytes`: Optional, for 8-bit quantization on Qwen model
- `qwen-vl-utils`: Utilities for Qwen vision processing

### Step 3: Verify Installation

Test that all packages are installed:

```bash
python -c "import torch, cv2, transformers; print('✓ All imports successful')"
```

If you get errors, check that you're in the correct conda environment.

## How to Use

### 1. Select a Model

Open `unified_vlm_webcam.py` and find the model selection section (around line 186):

```python
# To use LFM2-VL:
model = LFM2VLModel()
# model = Qwen2VLModel()

# To use Qwen2.5-VL instead:
# model = LFM2VLModel()
model = Qwen2VLModel()
```

Comment out one model and uncomment the other.

### 2. Run the Script

```bash
python unified_vlm_webcam.py
```

You'll see:
- Model loading progress
- Webcam opening confirmation
- A window showing your live webcam feed

### 3. Interact

- **Press SPACE**: Analyze the current frame
  - The model will process the image
  - Results print to the console
  - Takes 3-30 seconds depending on the model

- **Press Q**: Quit the application

### Example Output

```
Loading LFM2-VL...
✓ LFM2-VL loaded successfully

Opening webcam...
✓ Webcam opened

Instructions:
- Press SPACE to analyze the current frame
- Press 'Q' to quit

[Processing]
Result: Red hexagon, STOP, octagon shape with white border
```

## Troubleshooting

### "Could not open webcam at /dev/video0"

- Check if your webcam is connected: `ls /dev/video*`
- Try a different video device number (e.g., `/dev/video1`)
- On macOS, you may need to grant camera permissions

### "CUDA out of memory"

- This usually means your GPU doesn't have enough VRAM for the Qwen model
- Try the LFM2-VL model instead (smaller model)
- Or reduce the model size using quantization

### "ModuleNotFoundError: No module named 'transformers'"

- Make sure you're in the conda environment: `conda activate vlm_env`
- Reinstall: `pip install transformers`

### "ImportError: libGL.so.1"

- On headless systems, install: `sudo apt-get install libgl1-mesa-glx`

## Model Comparison

| Feature | LFM2-VL | Qwen2.5-VL |
|---------|---------|-----------|
| Size | 1.6B params | 3B params |
| Speed | Fast | Medium |
| Quality | Good | Better |
| VRAM | ~4GB | ~8GB |
| Best For | Quick analysis | Detailed understanding |

## Tips for Better Results

1. **Good lighting**: Models work best in well-lit environments
2. **Clear subjects**: Keep the subject you want analyzed in focus
3. **Steady camera**: Use a tripod or stable surface
4. **Modify the prompt**: Edit `ANALYSIS_PROMPT` in the script for different types of analysis

## Learning Resources

- **Transformers Library**: https://huggingface.co/docs/transformers/
- **LFM2-VL Model Card**: https://huggingface.co/LiquidAI/LFM2-VL-1.6B
- **Qwen2.5-VL Model Card**: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
- **OpenCV Documentation**: https://docs.opencv.org/

## License

This example code is provided as-is for educational purposes.
