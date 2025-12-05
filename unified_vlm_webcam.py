"""
Simple VLM Webcam Example
This script captures frames from your webcam and analyzes them using either
the LFM2-VL or Qwen2.5-VL vision models.

Controls:
- Press SPACE to analyze the current frame
- Press 'Q' to quit
"""

import platform
import sys
import tempfile
from abc import ABC, abstractmethod

import cv2
import torch


# ============================================================================
# Abstract Base Class for Vision Models
# ============================================================================
class VisionModel(ABC):
    """
    Base class for different vision language models.
    This allows us to treat different models with the same interface.
    """

    def __init__(self, name):
        self.name = name
        self.model = None
        self.processor = None

    @abstractmethod
    def load(self):
        """Load the model and processor"""
        pass

    @abstractmethod
    def analyze(self, image_path, prompt):
        """
        Analyze an image and return text result.

        Args:
            image_path: Path to the image file
            prompt: Text prompt for the model

        Returns:
            String result from the model
        """
        pass


# ============================================================================
# LFM2-VL Model Implementation
# ============================================================================
class LFM2VLModel(VisionModel):
    """LFM2-VL model from LiquidAI"""

    def __init__(self):
        super().__init__("LFM2-VL")

    def load(self):
        """Download and load the LFM2-VL model"""
        print(f"Loading {self.name}...")
        from transformers import AutoModelForImageTextToText, AutoProcessor

        model_id = "LiquidAI/LFM2-VL-1.6B"
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, device_map="auto", dtype="bfloat16")
        self.processor = AutoProcessor.from_pretrained(model_id)
        print(f"✓ {self.name} loaded successfully\n")

    def analyze(self, image_path, prompt):
        """Analyze image using LFM2-VL"""
        # Create a conversation with the image and prompt
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            },
        ]

        # Prepare inputs for the model
        inputs = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            tokenize=True,
        ).to(self.model.device)

        # Generate output
        outputs = self.model.generate(**inputs, max_new_tokens=64)
        result = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]

        return result


# ============================================================================
# Qwen2.5-VL Model Implementation
# ============================================================================
class Qwen2VLModel(VisionModel):
    """Qwen2.5-VL model from Alibaba"""

    def __init__(self):
        super().__init__("Qwen2.5-VL")

    def load(self):
        """Download and load the Qwen2.5-VL model"""
        print(f"Loading {self.name}...")
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        # Set pixel range for image processing
        min_pixels = 256 * 28 * 28
        max_pixels = 1280 * 28 * 28

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            dtype="auto",
            device_map="auto",
        )
        self.processor = AutoProcessor.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            use_fast=False,
        )
        print(f"✓ {self.name} loaded successfully\n")

    def analyze(self, image_path, prompt):
        """Analyze image using Qwen2.5-VL"""
        from qwen_vl_utils import process_vision_info

        # Create a message with the image and prompt
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # Prepare text and image inputs
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)

        # Process inputs
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        # Automatically use GPU if available, otherwise fall back to CPU
        device = "cuda" if torch.cuda.is_available() else "cpu"
        inputs = inputs.to(device)

        # Generate output
        generated_ids = self.model.generate(**inputs, max_new_tokens=128)
        generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        result = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        return result


# ============================================================================
# MODEL SELECTION
# ============================================================================
# Uncomment the model you want to use. Only one should be uncommented.

model = LFM2VLModel()
# model = Qwen2VLModel()

# ============================================================================
# CAMERA DEVICE SELECTION
# ============================================================================
# Automatically detect camera based on operating system
# For Linux/Mac: Uses /dev/video0 by default
# For Windows: Auto-detects using device index (usually 0)


def get_camera_device():
    """
    Automatically detect and return the appropriate camera device.
    - Windows: Returns device index (usually 0)
    - Linux/Mac: Returns device path (e.g., '/dev/video0')
    """
    system = platform.system()

    if system == "Windows":
        # Windows uses device index (0 is the default camera)
        return 0
    else:
        # Linux and macOS use /dev/video0
        return "/dev/video0"


# Set the camera device
CAMERA_DEVICE = get_camera_device()

# ============================================================================
# Common Message Definition
# ============================================================================
# This prompt is used by both models for analysis
ANALYSIS_PROMPT = (
    "Output the shape of the sign, the text, and the symbol on it with a comma separating them. No extra explanation."
)


# ============================================================================
# Main Script
# ============================================================================
def main():
    """Main loop for webcam capture and analysis"""

    # Load the selected model
    model.load()

    # Open the webcam using the automatically detected camera device
    print("Opening webcam...")
    cap = cv2.VideoCapture(CAMERA_DEVICE)

    if not cap.isOpened():
        print("ERROR: Could not open webcam")
        print(f"Camera device: {CAMERA_DEVICE}")
        print("Make sure your webcam is connected and enabled.")
        sys.exit(1)

    # Set webcam resolution (adjust if needed)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("✓ Webcam opened")

    print("\nInstructions:")
    print("- Press SPACE to analyze the current frame")
    print("- Press 'Q' to quit\n")

    # Create a single window for displaying frames
    window_name = f"{model.name} Webcam"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            # Capture a frame from the webcam
            ret, frame = cap.read()

            if not ret:
                print("ERROR: Failed to read frame from webcam")
                break

            # Display the webcam feed
            cv2.imshow(window_name, frame)

            # Wait for user input (1 ms timeout)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):  # SPACE key pressed
                print("\n[Processing]")

                # Save frame temporarily
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    cv2.imwrite(tmp.name, frame)
                    temp_path = tmp.name

                try:
                    # Analyze the frame with the model
                    result = model.analyze(temp_path, ANALYSIS_PROMPT)
                    print("\n" + "[Result]")
                    print(result + "\n")
                except Exception as e:
                    print(f"Error during analysis: {e}\n")

            elif key == ord("q") or key == ord("Q"):  # Q key pressed
                print("\nExiting...")
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        # Clean up
        cap.release()
        cv2.destroyAllWindows()
        print("Done!")


if __name__ == "__main__":
    main()
