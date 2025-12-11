#!/bin/bash

# Configuration
INPUT_FOLDER="/overlay_ws/src/kairos_agent/scripts/transfer/input"
OUTPUT_FOLDER="/overlay_ws/src/kairos_agent/scripts/transfer/output_gemini"
PROCESSED_LIST="${INPUT_FOLDER}/.processed_files_gemini"

# Script directory (where this script is located)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Ensure folders exist
mkdir -p "$OUTPUT_FOLDER"
mkdir -p "$INPUT_FOLDER"

# Initialize processed files list if it doesn't exist
touch "$PROCESSED_LIST"

echo "Watching for any .jpg files in ${INPUT_FOLDER}..."
echo "Press Ctrl+C to stop"

# Function to check if file was already processed
is_processed() {
    local file="$1"
    [ -f "$PROCESSED_LIST" ] && grep -Fxq "$file" "$PROCESSED_LIST" 2>/dev/null
    return $?
}

# Function to mark file as processed
mark_processed() {
    local file="$1"
    echo "$file" >> "$PROCESSED_LIST"
}

# Function to process the image
process_image() {
    local input_path="$1"
    local filename=$(basename "$input_path")
    local basename="${filename%.*}"
    local timestamp=$(date +%Y%m%d_%H%M%S)
    local npz_file="${INPUT_FOLDER}/${basename}.npz"
    
    echo "[$(date)] Detected ${filename}, starting Gemini segmentation..."
    
    # Mark as being processed
    mark_processed "$input_path"
    
    # Use output folder directly - no subdirectories
    echo "[$(date)] Using output directory: ${OUTPUT_FOLDER}"
    
    # Clean old files from output folder
    echo "[$(date)] Cleaning old files from output folder..."
    rm -f "${OUTPUT_FOLDER}"/*.png "${OUTPUT_FOLDER}"/*.npy "${OUTPUT_FOLDER}"/*.npz
    
    # Change to script directory to run the Python script
    cd "$SCRIPT_DIR"
    
    # Use the filename (without extension) as the text prompt for segmentation
    local text_prompt="$basename"
    
    # Run gemini_segmentation.py with text prompt
    echo "[$(date)] Running Gemini segmentation on: ${input_path}"
    echo "[$(date)] Text prompt (object to segment): ${text_prompt}"
    
    python3 -c "
from gemini_segmentation import extract_segmentation_masks
extract_segmentation_masks('$input_path', '$OUTPUT_FOLDER', '$text_prompt')
" 2>&1
    
    local exit_code=$?
    echo "[$(date)] Python script exit code: ${exit_code}"
    
    if [ $exit_code -eq 0 ]; then
        echo "[$(date)] Processing completed successfully"
        
        # List generated files for debugging
        echo "[$(date)] Files in output directory:"
        ls -la "$OUTPUT_FOLDER"
        
        # Use the combined mask.png file
        local mask_file="$OUTPUT_FOLDER/mask.png"
        
        if [ -f "$mask_file" ]; then
            echo "[$(date)] Converting mask to segmap.npy with resolution 480x640..."
            python3 -c "
import cv2
import numpy as np
from PIL import Image

# Read the combined mask
mask_img = Image.open('$mask_file').convert('L')
mask_array = np.array(mask_img)

# Resize to 480x640
mask_resized = cv2.resize(mask_array, (640, 480), interpolation=cv2.INTER_NEAREST)

# Convert to binary segmentation (0 for background, 1 for object)
segmap = np.where(mask_resized > 128, 1, 0).astype(np.uint8)

# Save to output folder
np.save('$OUTPUT_FOLDER/segmap.npy', segmap)
print('Saved segmap.npy with shape:', segmap.shape)
"
            if [ $? -eq 0 ]; then
                echo "[$(date)] Successfully created segmap.npy"
                
                # Add segmap.npy to .npz if it exists
                if [ -f "$npz_file" ]; then
                    echo "[$(date)] Adding segmap.npy to npz and saving as rgbd_image_new.npz..."
                    NPZ_PATH="$npz_file" SEGMAP_PATH="$OUTPUT_FOLDER/segmap.npy" OUT_PATH="$OUTPUT_FOLDER/rgbd_image_new.npz" \
                    python3 -c "
import numpy as np
import os

npz_path = os.environ['NPZ_PATH']
segmap_path = os.environ['SEGMAP_PATH']
out_path = os.environ['OUT_PATH']

# Load existing npz data
existing = dict(np.load(npz_path))

# Load segmap
segmap = np.load(segmap_path)

# Add segmap to existing data
existing['segmap'] = segmap

# Save combined data
np.savez(out_path, **existing)
print('Saved rgbd_image_new.npz with segmap')
"
                    if [ $? -eq 0 ]; then
                        echo "[$(date)] Successfully created rgbd_image_new.npz"
                    else
                        echo "[$(date)] Error: Failed to create rgbd_image_new.npz"
                    fi
                else
                    echo "[$(date)] Warning: ${basename}.npz not found in input folder"
                fi
            else
                echo "[$(date)] Error: Failed to create segmap.npy"
            fi
        else
            echo "[$(date)] Warning: mask.png not found in ${OUTPUT_FOLDER}"
        fi
        
        echo "[$(date)] Results saved to: ${OUTPUT_FOLDER}"
        
        # Remove processed image from input folder
        rm "$input_path"
        echo "[$(date)] Removed ${filename} from input folder"
        
        # Remove .npz file from input folder if it exists
        if [ -f "$npz_file" ]; then
            rm "$npz_file"
            echo "[$(date)] Removed ${basename}.npz from input folder"
        fi
        
    else
        echo "[$(date)] Error: Processing failed"
    fi
    
    echo "[$(date)] Ready for next image..."
}

# Main watch loop
while true; do
    # Find all .jpg files in input folder
    for jpg_file in "${INPUT_FOLDER}"/*.jpg; do
        # Check if the glob matched any files
        [ -e "$jpg_file" ] || continue
        
        # Skip if already processed
        if is_processed "$jpg_file"; then
            continue
        fi
        
        # Wait a moment to ensure file is fully written
        sleep 2
        
        # Check again to ensure file still exists
        if [ -f "$jpg_file" ]; then
            process_image "$jpg_file"
        fi
    done
    
    # Sleep before next check
    sleep 1
done
