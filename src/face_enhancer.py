import os
import glob
import cv2
from gfpgan import GFPGANer

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__)) 

INPUT_DIR = r"C:\Users\MANISHA\Downloads\images"
OUTPUT_DIR = os.path.join(INPUT_DIR, "enhanced_photos")

MODEL_PATH = os.path.join(PROJECT_ROOT, "..", "models", "GFPGANv1.3.pth")

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

try:
    face_processor = GFPGANer(
        model_path=MODEL_PATH, 
        upscale=4,
        arch='clean',
        channel_multiplier=2,
        bg_upsampler=None
    )
except Exception as e:
    print(f"FATAL: Could not initialize GFPGAN model.")
    print(f"Check if the model file exists at: {MODEL_PATH}")
    print(f"Error details: {e}")
    exit()

ALLOWED_EXTS = ['*.jpg', '*.JPG', '*.jpeg', '*.PNG', '*.png']
image_files = []

for ext in ALLOWED_EXTS:
    image_files.extend(glob.glob(os.path.join(INPUT_DIR, ext)))

if not image_files:
    print(f"No valid images found in folder: {INPUT_DIR}. Exiting.")
    exit()

print(f"Starting enhancement for {len(image_files)} photos...")

for idx, file_path in enumerate(image_files):
    original_photo = cv2.imread(file_path, cv2.IMREAD_COLOR)
    
    if original_photo is None:
        print(f"[{idx+1}/{len(image_files)}] WARNING: Skipping unreadable file: {os.path.basename(file_path)}")
        continue

    try:
        _, _, enhanced_face = face_processor.enhance(
            original_photo,
            has_aligned=False,
            only_center_face=False,
            paste_back=True
        )
    except Exception as e:
        print(f"[{idx+1}/{len(image_files)}] ERROR during enhancement of {os.path.basename(file_path)}: {e}")
        continue

    base_name = os.path.basename(file_path)
    output_path = os.path.join(OUTPUT_DIR, f"ENHANCED_{base_name}") 
    cv2.imwrite(output_path, enhanced_face)

    print(f"[{idx+1}/{len(image_files)}] Success! Saved: {os.path.basename(output_path)}")

print("\n--- All image processing complete. Check the 'enhanced_photos' folder. ---")



