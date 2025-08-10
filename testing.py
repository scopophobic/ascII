# video_to_ascii.py (Final Version)
#
# Description:
# This script converts a video file into ASCII art and plays it in the terminal.
# It uses the robust image conversion logic we developed, applying it to each
# frame of the video to create a smooth animation.
#
# Author: Gemini
#
# How to run:
# 1. Make sure you have Python 3 installed.
# 2. Install the required library: pip install opencv-python numpy
# 3. Save this file as "video_to_ascii.py".
# 4. Place a video file (e.g., "my_video.mp4") in the same directory.
# 5. Run from your terminal: python video_to_ascii.py my_video.mp4
#
# For best results, use the --threshold and --invert flags:
#    Example: python video_to_ascii.py my_video.mp4 --threshold --invert

import cv2
import argparse
import os
import time
import math

# A more detailed 70-character ramp for better clarity and definition.
ASCII_CHARS_MAP = '`^",:;Il!i~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$'

def resize_image(image, new_width=120):
    """Resizes an image while maintaining its aspect ratio."""
    (original_height, original_width) = image.shape
    aspect_ratio_correction = 0.55
    aspect_ratio = original_height / float(original_width)
    new_height = int(aspect_ratio * new_width * aspect_ratio_correction)
    resized_image = cv2.resize(image, (new_width, new_height))
    return resized_image

def pixels_to_ascii(image, ascii_chars):
    """
    Maps each pixel's intensity to an ASCII character in a robust way.
    This function clamps values to prevent mathematical errors.
    """
    pixels = image.flatten()
    num_available_chars = len(ascii_chars)
    
    # Create the ASCII string by safely mapping each pixel
    ascii_list = []
    for p in pixels:
        # Map pixel value (0-255) to an index (0 to len-1)
        index = int((p / 255) * (num_available_chars - 1))
        
        # Clamp the index to ensure it's always within the valid range
        safe_index = max(0, min(index, num_available_chars - 1))
        ascii_list.append(ascii_chars[safe_index])
        
    ascii_str = "".join(ascii_list)
    
    # Split the long string of characters into lines based on the image width
    num_chars_in_row = image.shape[1]
    ascii_img = "\n".join([ascii_str[i:i + num_chars_in_row] for i in range(0, len(ascii_str), num_chars_in_row)])
    return ascii_img

def main():
    """Main function to parse arguments, read the video, and play it as ASCII."""
    parser = argparse.ArgumentParser(description="Converts a video file to ASCII art.")
    parser.add_argument("video_path", help="The path to the input video file.")
    parser.add_argument("--width", type=int, default=120, help="The width of the output in characters.")
    parser.add_argument("--fps", type=float, default=None, help="Custom frames per second for playback.")
    parser.add_argument("--invert", action="store_true", help="Invert the output.")
    parser.add_argument("--threshold", type=int, nargs='?', const=127, default=None,
                        help="Apply a binary threshold to force contrast. "
                             "Optionally provide a value (0-255), defaults to 127.")

    args = parser.parse_args()

    # Determine the character map and thresholding type based on the invert flag
    if args.invert:
        ascii_chars = ASCII_CHARS_MAP[::-1]
        threshold_type = cv2.THRESH_BINARY_INV
    else:
        ascii_chars = ASCII_CHARS_MAP
        threshold_type = cv2.THRESH_BINARY

    video_path = args.video_path
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at '{video_path}'")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file '{video_path}'.")
        return

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    playback_fps = args.fps if args.fps is not None else video_fps
    if playback_fps <= 0:
        playback_fps = 24

    delay_between_frames = 1 / playback_fps

    # Create a CLAHE object for adaptive contrast.
    # Increased clipLimit from 3.0 to 5.0 for more aggressive contrast.
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))

    print("Starting ASCII playback... Press Ctrl+C to exit.")
    time.sleep(1)

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            # --- Apply the Image Conversion Logic to Each Frame ---
            # 1. Convert to grayscale
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # 2. Enhance contrast using CLAHE
            enhanced_frame = clahe.apply(gray_frame)
            
            # 3. Apply binary thresholding (if requested)
            if args.threshold is not None:
                _, processed_frame = cv2.threshold(enhanced_frame, args.threshold, 255, threshold_type)
            else:
                processed_frame = enhanced_frame

            # 4. Resize the image for the terminal
            resized_frame = resize_image(processed_frame, args.width)

            # 5. Convert pixels to ASCII characters
            ascii_frame = pixels_to_ascii(resized_frame, ascii_chars)

            # --- Terminal Output ---
            os.system('cls' if os.name == 'nt' else 'clear')
            print(ascii_frame)
            time.sleep(delay_between_frames)

    except KeyboardInterrupt:
        print("\nPlayback stopped by user.")
    except Exception as e:
        print(f"\nAn unexpected error occurred during playback: {e}")
    finally:
        cap.release()
        print("Finished.")

if __name__ == "__main__":
    main()
