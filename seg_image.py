import os
import io
import json
import time
import base64
import numpy as np
from PIL import Image
from dotenv import load_dotenv
from google import genai
from google.genai import types

# -----------------------
# CONFIG
# -----------------------
INPUT_DIR = "/home/ubuntu/workspaces/kinova_ws/src/kinova-transfer"
INPUT_FILENAME = "rgbd_image.npz"   # file to wait for inside INPUT_DIR
OUTPUT_DIR = "/home/ubuntu/workspaces/kinova_ws/src/kinova-transfer/hack_fld"
OBJECTS_TO_SEGMENT = ["Tape", "Bottle", "Box"]
POLL_INTERVAL_SEC = 0.5  # how often to check for new file

# -----------------------
# 1. Load API Key
# -----------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise Exception("API key not found! Put it in .env as GEMINI_API_KEY")

client = genai.Client(api_key=api_key)

# -----------------------
# Helper: parse JSON from markdown fencing
# -----------------------
def parse_json(json_output: str):
    lines = json_output.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "json":
            json_output = "\n".join(lines[i + 1 :])
            output = json_output.split("")[0]
            return output
    return json_output

# -----------------------
# Helper: load RGB array from .npy or .npz
# -----------------------
def load_rgb_array(path: str) -> np.ndarray:
    """
    Loads an RGB image array from either:
    - .npy  (saved array)
    - .npz  (dict-like container with one or more arrays)

    Returns a NumPy array of shape (H, W, 3).
    """
    data = np.load(path)

    # If it's an npz (NpzFile), select a suitable key
    if isinstance(data, np.lib.npyio.NpzFile):
        print(f"Loaded NPZ file: {path}")
        print("Available keys:", data.files)

        preferred_keys = ["rgb", "color", "image", "rgb_image", "color_image"]
        key_to_use = None

        # Try preferred keys first
        for k in preferred_keys:
            if k in data.files:
                key_to_use = k
                break

        # If no preferred key, just take the first one
        if key_to_use is None:
            key_to_use = data.files[0]
            print(f"No preferred key found, using first key: {key_to_use}")
        else:
            print(f"Using key: {key_to_use}")

        arr = data[key_to_use]
    else:
        # .npy case: data is already a NumPy array
        arr = data

    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(
            f"Loaded array has shape {arr.shape}, which doesn't look like (H, W, 3+)."
        )

    # If more than 3 channels, keep only RGB
    if arr.shape[2] > 3:
        arr = arr[:, :, :3]

    # Ensure uint8
    arr = arr.astype(np.uint8)
    return arr

# -----------------------
# Main function to extract segmentation masks
# -----------------------
def extract_segmentation_masks_from_npy(
    rgb_npy_path: str,
    objects: list,
    output_dir: str = OUTPUT_DIR,
):
    # -----------------------
    # 0. Load original NPZ to get depth and K (if available)
    # -----------------------
    depth = None
    K = None

    data = np.load(rgb_npy_path)
    if isinstance(data, np.lib.npyio.NpzFile):
        if "depth" in data.files:
            depth = data["depth"]
        if "K" in data.files:
            K = data["K"]
        print("Depth present:", depth is not None)
        print("K present:", K is not None)
    else:
        print("Warning: input is not .npz, depth and K will not be saved in the output.")

    # -----------------------
    # 1. Load RGB from .npy/.npz and convert to Pillow Image
    # -----------------------
    rgb_array = load_rgb_array(rgb_npy_path)  # shape: (H, W, 3)
    full_res_im = Image.fromarray(rgb_array)  # full resolution image
    original_size = full_res_im.size  # (W, H)
    orig_w, orig_h = original_size

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # ⚠️ NO RESIZING: use original resolution
    im = full_res_im
    resized_w, resized_h = im.size  # same as original

    # Convert image to PNG bytes for Gemini
    with io.BytesIO() as buf:
        im.save(buf, format="PNG")
        image_bytes = buf.getvalue()

    # Prepare prompt
    obj_list = ", ".join(objects)
    prompt = f"""
You are a robotics vision model.
Segment ONLY the tape in image.

Output format:
- Return a JSON list (array) of segmentation masks.
- Each entry must contain:
  - "box_2d": 2D bounding box [ymin, xmin, ymax, xmax] normalized to [0, 1000]
  - "mask": PNG mask in base64
  - "label": text label for the object

Rules:
- Use the input image resolution as-is.
- Background = pure black (0,0,0)
- Only the RED portion of the object should be visible in the mask.
- If you find no objects, return an empty JSON array: []
"""

    # -----------------------
    # Call Gemini ER 1.5
    # -----------------------
    response = client.models.generate_content(
        model="gemini-robotics-er-1.5-preview",
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
            types.Part.from_text(text=prompt),
        ],
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=0)
        ),
    )

    # -----------------------
    # Robust JSON extraction with graceful fallback
    # -----------------------
    raw_text = (getattr(response, "text", "") or "").strip()
    print("RAW MODEL TEXT RESPONSE:\n", raw_text)

    clean_text = parse_json(raw_text).strip()

    items = []
    if not clean_text:
        print("No JSON returned, assuming no detections.")
    else:
        # If it doesn't look like JSON (e.g. plain sentence), treat as no detections
        if not clean_text.lstrip().startswith("[") and not clean_text.lstrip().startswith("{"):
            print("Model did not return JSON, assuming no detections.")
        else:
            try:
                items = json.loads(clean_text)
            except json.JSONDecodeError:
                print("=== JSON PARSE ERROR ===")
                print("Raw text from model:")
                print(raw_text)
                print("After parse_json():")
                print(clean_text)
                print("Treating this as 'no detections'.")
                items = []

    # -----------------------
    # Prepare a single segmap (union of all masks)
    # -----------------------
    # scale from resized → original (here they are identical, but keep for safety)
    scale_x = orig_w / resized_w
    scale_y = orig_h / resized_h

    segmap = Image.new("L", (orig_w, orig_h), 0)  # full-size segmentation map
    seg_pixels = segmap.load()

    for i, item in enumerate(items):
        box = item["box_2d"]
        # box is [ymin, xmin, ymax, xmax] in [0, 1000]
        y0 = int(box[0] / 1000 * resized_h)
        x0 = int(box[1] / 1000 * resized_w)
        y1 = int(box[2] / 1000 * resized_h)
        x1 = int(box[3] / 1000 * resized_w)

        if y0 >= y1 or x0 >= x1:
            print(f"Skipping invalid box: {box}")
            continue

        # Decode mask and create local mask
        png_str = item["mask"]
        if png_str.startswith("data:image/png;base64,"):
            png_str = png_str.removeprefix("data:image/png;base64,")
        mask_data = base64.b64decode(png_str)
        mask = Image.open(io.BytesIO(mask_data)).convert("L")
        # Use Image.BILINEAR for compatibility
        mask = mask.resize((x1 - x0, y1 - y0), Image.BILINEAR)
        mask_array = np.array(mask)

        # Map resized mask box to original coordinates, update segmap
        for y in range(y0, y1):
            for x in range(x0, x1):
                orig_x = int(x * scale_x)
                orig_y = int(y * scale_y)
                if 0 <= orig_x < orig_w and 0 <= orig_y < orig_h:
                    if mask_array[y - y0, x - x0] > 128:
                        seg_pixels[orig_x, orig_y] = 255

    # -----------------------
    # Save final segmap.png
    # -----------------------
    segmap_png_path = os.path.join(output_dir, "segmap.png")
    segmap.save(segmap_png_path)
    print(f"Saved segmap PNG to {segmap_png_path}")

    # Convert segmap to numpy
    segmap_array = np.array(segmap)

    # -----------------------
    # Save combined segmap + rgb + depth + K into one .npz
    # -----------------------
    combined_npz_path = os.path.join(output_dir, "rgbd_image.npz")

    # Build kwargs dynamically based on what we have
    npz_kwargs = {
        "segmap": segmap_array,
        "rgb": rgb_array,   # original RGB image as numpy array
    }
    if depth is not None:
        npz_kwargs["depth"] = depth
    if K is not None:
        npz_kwargs["K"] = K

    np.savez(combined_npz_path, **npz_kwargs)
    print(f"Saved combined segmap/rgb/depth/K to {combined_npz_path}")

    # -----------------------
    # Print resolution check
    # -----------------------
    print(f"RGB input resolution: {rgb_array.shape[1]}x{rgb_array.shape[0]}")
    print(f"Segmap resolution: {segmap_array.shape[1]}x{segmap_array.shape[0]}")
    if (
        rgb_array.shape[0] == segmap_array.shape[0]
        and rgb_array.shape[1] == segmap_array.shape[1]
    ):
        print("Resolution match ✅")
    else:
        print("Resolution mismatch ❌")


# -----------------------
# Continuous watcher
# -----------------------
if __name__ == "__main__":
    input_path = os.path.join(INPUT_DIR, INPUT_FILENAME)
    print(f"Watching for file: {input_path}")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            if os.path.exists(input_path):
                print(f"\n=== Detected input file: {input_path} ===")
                try:
                    extract_segmentation_masks_from_npy(
                        input_path,
                        OBJECTS_TO_SEGMENT,
                        OUTPUT_DIR,
                    )
                    # Delete input after successful processing
                    os.remove(input_path)
                    print(f"Deleted input file: {input_path}")
                except Exception as e:
                    print(f"Error while processing {input_path}: {e}")
                    # Optional: move the file to a 'failed' folder instead of deleting
                print("Waiting for next file...")
            time.sleep(POLL_INTERVAL_SEC)
    except KeyboardInterrupt:
        print("\nStopped by user.")