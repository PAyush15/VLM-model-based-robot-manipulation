from google import genai
from google.genai import types
from PIL import Image, ImageDraw
import io
import base64
import json
import numpy as np
import os
from dotenv import load_dotenv

# Load API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

def parse_json(json_output: str):
  # Parsing out the markdown fencing
  lines = json_output.splitlines()
  found = False
  for i, line in enumerate(lines):
    if line.strip() == "```json":
      json_output = "\n".join(lines[i+1:])  # Remove everything before "```json"
      json_output = json_output.split("```")[0]  # Remove everything after the closing "```"
      found = True
      break  # Exit the loop once "```json" is found
  
  if not found and json_output.startswith("```"):
    # Handle case where it starts with ``` but no json marker
    json_output = json_output.split("```")[1].split("```")[0]
    if json_output.startswith("json"):
      json_output = json_output[4:]
  
  return json_output.strip()

def extract_segmentation_masks(image_path: str, output_dir: str = "segmentation_outputs", text_prompt: str = None):
  """
  Extract segmentation masks for specific objects in the image
  
  Args:
      image_path: Path to the input image
      output_dir: Directory to save outputs
      text_prompt: Specific object(s) to segment (e.g., "cylinder", "red cube"). If None, segments all objects.
  """
  # Load and resize image
  im = Image.open(image_path)
  im.thumbnail([1024, 1024], Image.Resampling.LANCZOS)

  # Build prompt based on whether specific object is requested
  if text_prompt:
    prompt = f"""
    Give the segmentation masks for only the {text_prompt} that you can identify in this image.
    Output a JSON list of segmentation masks where each entry contains the 2D
    bounding box in the key "box_2d", the segmentation mask in key "mask", and
    the text label in the key "label". Use descriptive labels.
    Only include objects matching: {text_prompt}
    """
    print(f"🎯 Segmenting specific object: {text_prompt}")
  else:
    prompt = """
    Give the segmentation masks for all objects you can identify.
    Output a JSON list of segmentation masks where each entry contains the 2D
    bounding box in the key "box_2d", the segmentation mask in key "mask", and
    the text label in the key "label". Use descriptive labels.
    """
    print(f"🎯 Segmenting all objects")

  config = types.GenerateContentConfig(
    thinking_config=types.ThinkingConfig(thinking_budget=0) # set thinking_budget to 0 for better results in object detection
  )

  response = client.models.generate_content(
    model="gemini-robotics-er-1.5-preview",
    contents=[prompt, im], # Pillow images can be directly passed as inputs (which will be converted by the SDK)
    config=config
  )

  # Parse JSON response
  print(f"✅ Got response from Gemini")
  parsed = parse_json(response.text)
  items = json.loads(parsed)
  
  print(f"📦 Detected {len(items)} matching object(s)")

  # Create output directory
  os.makedirs(output_dir, exist_ok=True)

  # Create a combined mask image (black background, white for segmented areas)
  combined_mask = Image.new('L', im.size, 0)  # All black initially
  combined_mask_draw = ImageDraw.Draw(combined_mask)
  
  # Create a colored segmentation (original image colors only on segmented areas, black elsewhere)
  colored_segmentation = Image.new('RGBA', im.size, (0, 0, 0, 255))  # Black background
  
  # Create overlay with semi-transparent highlight on segmented areas
  overlay_with_highlight = im.convert('RGBA').copy()  # Start with full RGB image

  # Process each mask
  for i, item in enumerate(items):
      # Get bounding box coordinates
      box = item["box_2d"]
      y0 = int(box[0] / 1000 * im.size[1])
      x0 = int(box[1] / 1000 * im.size[0])
      y1 = int(box[2] / 1000 * im.size[1])
      x1 = int(box[3] / 1000 * im.size[0])

      # Skip invalid boxes
      if y0 >= y1 or x0 >= x1:
          continue

      # Process mask
      png_str = item["mask"]
      if not png_str.startswith("data:image/png;base64,"):
          continue

      # Remove prefix
      png_str = png_str.removeprefix("data:image/png;base64,")
      mask_data = base64.b64decode(png_str)
      mask = Image.open(io.BytesIO(mask_data))

      # Resize mask to match bounding box
      mask = mask.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR)

      # Convert mask to numpy array for processing
      mask_array = np.array(mask)

      # Add this mask to the combined mask
      # Create a temporary full-size mask for this object
      temp_mask = Image.new('L', im.size, 0)
      temp_mask_draw = ImageDraw.Draw(temp_mask)
      
      # Draw the mask at its bounding box position
      for y in range(y0, y1):
          for x in range(x0, x1):
              if mask_array[y - y0, x - x0] > 128:  # Threshold for mask
                  temp_mask_draw.point((x, y), fill=255)
      
      # Combine with the overall mask
      combined_mask = Image.fromarray(np.maximum(np.array(combined_mask), np.array(temp_mask)))
      
      # For colored segmentation, paste the original image colors where mask is white
      temp_mask_np = np.array(temp_mask)
      im_rgba = im.convert('RGBA')
      colored_seg_np = np.array(colored_segmentation)
      im_np = np.array(im_rgba)
      
      # Where mask is white (255), use original image; otherwise keep black
      for c in range(3):  # RGB channels
          colored_seg_np[:, :, c] = np.where(temp_mask_np > 128, im_np[:, :, c], colored_seg_np[:, :, c])
      colored_seg_np[:, :, 3] = 255  # Keep alpha fully opaque
      
      colored_segmentation = Image.fromarray(colored_seg_np)
      
      # For overlay with highlight, add a semi-transparent green tint on segmented area
      overlay_np = np.array(overlay_with_highlight)
      for y in range(y0, y1):
          for x in range(x0, x1):
              if mask_array[y - y0, x - x0] > 128:
                  # Blend with green highlight (60% original, 40% green)
                  overlay_np[y, x, 0] = int(overlay_np[y, x, 0] * 0.6)  # Reduce red
                  overlay_np[y, x, 1] = int(min(255, overlay_np[y, x, 1] * 0.6 + 255 * 0.4))  # Add green
                  overlay_np[y, x, 2] = int(overlay_np[y, x, 2] * 0.6)  # Reduce blue
      
      overlay_with_highlight = Image.fromarray(overlay_np)

  # Save the combined binary mask (white segmented area, black background)
  combined_mask.save(os.path.join(output_dir, "mask.png"))
  print(f"💾 Saved combined binary mask to mask.png")
  
  # Save the colored segmentation (original image colors only on segmented area, black elsewhere)
  colored_segmentation.save(os.path.join(output_dir, "segmented.png"))
  print(f"💾 Saved colored segmentation to segmented.png")
  
  # Save the overlay (full RGB image with highlighted segmented area)
  overlay_with_highlight.save(os.path.join(output_dir, "overlay.png"))
  print(f"💾 Saved full RGB overlay to overlay.png")
  
  print(f"✅ Segmentation complete! Saved to {output_dir}")

# Example usage
if __name__ == "__main__":
  import sys
  
  if len(sys.argv) < 2:
    print("Usage: python3 gemini_segmentation.py <image_path> [text_prompt]")
    print("Example: python3 gemini_segmentation.py cylinder.jpg cylinder")
    sys.exit(1)
  
  image_path = sys.argv[1]
  text_prompt = sys.argv[2] if len(sys.argv) > 2 else None
  
  extract_segmentation_masks(image_path, "segmentation_outputs", text_prompt)
