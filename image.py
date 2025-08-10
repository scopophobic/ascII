# image_to_ascii.py (Robust Version)
#
# Description:
# This script converts a single image file into ASCII art. This version
# includes a more robust pixel-to-character conversion function to prevent
# mathematical errors and handle a wider range of images.
#
# Author: Gemini
#
# How to run:
# 1. Make sure you have Python 3 installed.
# 2. Install the required library: pip install opencv-python numpy
# 3. Save this file as "image_to_ascii.py".
# 4. Place an image file (e.g., "my_image.jpg") in the same directory.
# 5. Run from your terminal: python image_to_ascii.py my_image.jpg
#
# For more detailed output, try the threshold and invert flags:
#    Example: python image_to_ascii.py my_image.jpg --threshold --invert

import cv2
import argparse
import os
import math

# A string of ASCII characters from darkest to lightest.
ASCII_CHARS_MAP = "B@#&WM0OQ$ZGUXzao*+~-':,. "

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
        
        # **FIX**: Clamp the index to ensure it's always within the valid range
        safe_index = max(0, min(index, num_available_chars - 1))
        ascii_list.append(ascii_chars[safe_index])
        
    ascii_str = "".join(ascii_list)
    
    # Split the long string of characters into lines based on the image width
    num_chars_in_row = image.shape[1]
    ascii_img = "\n".join([ascii_str[i:i + num_chars_in_row] for i in range(0, len(ascii_str), num_chars_in_row)])
    return ascii_img

def main():
    """Main function to parse arguments, read the image, and convert it to ASCII."""
    parser = argparse.ArgumentParser(description="Converts a single image file to ASCII art.")
    parser.add_argument("image_path", help="The path to the input image file.")
    parser.add_argument("--width", type=int, default=120, help="The width of the output in characters.")
    parser.add_argument("--invert", action="store_true", help="Invert the output. Use for images with dark subjects on light backgrounds.")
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

    image_path = args.image_path
    if not os.path.exists(image_path):
        print(f"Error: Image file not found at '{image_path}'")
        return

    # Load the image in grayscale mode directly
    gray_frame = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray_frame is None:
        print(f"Error: Could not read the image file. It may be corrupted or in an unsupported format.")
        return

    # Create a CLAHE object for adaptive contrast.
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced_frame = clahe.apply(gray_frame)
    
    # Apply binary thresholding (if requested)
    if args.threshold is not None:
        _, processed_frame = cv2.threshold(enhanced_frame, args.threshold, 255, threshold_type)
    else:
        processed_frame = enhanced_frame

    # Resize the image for the terminal
    resized_frame = resize_image(processed_frame, args.width)

    # Convert pixels to ASCII characters
    ascii_art = pixels_to_ascii(resized_frame, ascii_chars)

    # Print the final result
    print(ascii_art)

if __name__ == "__main__":
    main()
