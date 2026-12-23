
import os
import numpy as np
from PIL import Image, ImageEnhance



IMAGE_FOLDER = "/home/tala/Downloads/data/training_set/training_set"
OUTPUT_FOLDER = "demo_output"
IMAGES_PER_CLASS = 30
OUTPUT_SIZE = (256, 256)

def find_image(folder, keyword):
    
    if os.path.isdir(folder):
        
        for root, _dirs, files in os.walk(folder):
            
            for name in sorted(files):
               
                lower = name.lower()
                
                if keyword in lower and lower.endswith((".jpg", ".jpeg", ".png")):
                    
                    return os.path.join(root, name)
    
    return None


def load_image(keyword):
   
    path = find_image(IMAGE_FOLDER, keyword)
    
    if path:
       
        print(f"  Using real photo: {path}")
        
        return Image.open(path).convert("RGB")

    
    print(f"  No '{keyword}' photo found. Check IMAGE_FOLDER = '{IMAGE_FOLDER}'.")
    return None



def show_image_is_numbers(pil_image):
    print("\n" + "=" * 60)
    print("1 & 2.  AN IMAGE IS JUST NUMBERS (with a shape)")
    print("=" * 60)

    
    pixels = np.array(pil_image)

   
    height, width, channels = pixels.shape
    print(f"  Shape (Height, Width, Channels) = {pixels.shape}")
    print(f"    Height   = {height}  (rows of pixels, top to bottom)")
    print(f"    Width    = {width}  (columns of pixels, left to right)")
    print(f"    Channels = {channels}  (3 means Red, Green, Blue)")

    
    total = height * width * channels
    print(f"  Total numbers stored = {height} x {width} x {channels} = {total:,}")

   
    r, g, b = pixels[0, 0]
    print(f"  The top-left pixel is stored as: Red={r}, Green={g}, Blue={b}")
    print("  -> every value is between 0 (dark) and 255 (bright).")
   
    return pixels



def show_rgb_channels(pixels):
    print("\n" + "=" * 60)
    print("3.  RGB: three separate colour layers")
    print("=" * 60)

    
    red = pixels[:, :, 0]
    green = pixels[:, :, 1]
    blue = pixels[:, :, 2]

    
    print(f"  Average brightness of the RED   layer = {red.mean():.0f}")
    print(f"  Average brightness of the GREEN layer = {green.mean():.0f}")
    print(f"  Average brightness of the BLUE  layer = {blue.mean():.0f}")
    print("  Each layer is the same size as the image; stacking all three makes colour.")



def to_grayscale(pixels):
    
    gray = (0.299 * pixels[:, :, 0]
            + 0.587 * pixels[:, :, 1]
            + 0.114 * pixels[:, :, 2])
   
    return gray.astype(np.uint8)


def show_grayscale(pil_image, pixels):
    print("\n" + "=" * 60)
    print("4.  GRAYSCALE: squeeze 3 colour numbers into 1 brightness number")
    print("=" * 60)

    gray = to_grayscale(pixels)

    print(f"  Colour shape    = {pixels.shape}  (3 channels)")
    print(f"  Grayscale shape = {gray.shape}  (just 1 brightness value per pixel)")
    print("  -> grayscale uses about 3x LESS memory (colour is dropped).")

  
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    pil_image.save(os.path.join(OUTPUT_FOLDER, "1_original_colour.png"))
    
    Image.fromarray(gray).save(os.path.join(OUTPUT_FOLDER, "2_grayscale.png"))
    print(f"  Saved 1_original_colour.png and 2_grayscale.png in '{OUTPUT_FOLDER}/'")



def preprocess(pil_image, size=(128, 128)):
    print("\n" + "=" * 60)
    print("5 & 6.  THE PREPROCESSING PIPELINE")
    print("=" * 60)

   
    resized = pil_image.resize(size)
    print(f"  Resized to {size} so all images match.")

    
    resized = resized.convert("RGB")

   
    pixels = np.array(resized).astype("float32")
    print(f"  Before normalizing: min pixel = {pixels.min():.0f}, max = {pixels.max():.0f}")

    
    normalized = pixels / 255.0
    print(f"  After  normalizing: min pixel = {normalized.min():.2f}, "
          f"max = {normalized.max():.2f}  (small, tidy numbers)")
    print(f"  Final shape ready for a model = {normalized.shape}")

    return normalized


def show_batching(one_image):
    print("\n  BATCHING: models look at many images at once.")
   
    batch = np.stack([one_image, one_image, one_image, one_image])
    print(f"    One image shape  = {one_image.shape}")
    print(f"    Batch of 4 shape = {batch.shape}   (the leading 4 = batch size)")



def make_flip(pil_image):
    return pil_image.transpose(Image.FLIP_LEFT_RIGHT)


def make_rotate(pil_image, degrees=15):
    return pil_image.rotate(degrees)


def make_bright(pil_image, factor=1.4):
    return ImageEnhance.Brightness(pil_image).enhance(factor)


def show_augmentation(pil_image):
    print("\n" + "=" * 60)
    print("7.  DATA AUGMENTATION: make MORE training images from one")
    print("=" * 60)
    print("  Small random changes = new training examples (label stays the same).")

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
  
    base = pil_image.resize((128, 128)).convert("RGB")

    make_flip(base).save(os.path.join(OUTPUT_FOLDER, "3_aug_flip.png"))
    make_rotate(base).save(os.path.join(OUTPUT_FOLDER, "4_aug_rotate.png"))
    make_bright(base).save(os.path.join(OUTPUT_FOLDER, "5_aug_bright.png"))

    print("  Saved 3 new versions from ONE image:")
    print("    3_aug_flip.png    (mirrored left-right)")
    print("    4_aug_rotate.png  (rotated 15 degrees)")
    print("    5_aug_bright.png  (brightened)")
    print("  REMEMBER: only augment TRAINING images -- never test images.")



def find_images(folder, keyword, count):
    
    found = []
    if os.path.isdir(folder):
        for root, dirs, files in os.walk(folder):
          
            dirs.sort()
            for name in sorted(files):
                lower = name.lower()
                if keyword in lower and lower.endswith((".jpg", ".jpeg", ".png")):
                    found.append(os.path.join(root, name))
                    
                    if len(found) >= count:
                        return found
    return found


def generate_transforms_for_class(keyword, count, size=OUTPUT_SIZE):
    """
    For ONE class (e.g. "cat"): take `count` photos and, for EACH photo, save
    four new pictures -- grayscale, aug_flip, aug_rotate, aug_bright.

    Returns how many source images were successfully transformed.
    """
    print("\n" + "-" * 60)
    print(f"  Class '{keyword}': generating 4 pictures each for {count} images")
    print("-" * 60)

   
    paths = find_images(IMAGE_FOLDER, keyword, count + 20)
    
    if not paths:
        print(f"  No '{keyword}' images found. Check IMAGE_FOLDER = '{IMAGE_FOLDER}'.")
        return 0

   
    class_out = os.path.join(OUTPUT_FOLDER, keyword + "s")
    os.makedirs(class_out, exist_ok=True)

    
    done = 0
    for path in paths:
        
        if done >= count:
            break
        
        try:
            img = Image.open(path).convert("RGB")
            img = img.resize(size)
        except Exception:
            print(f"  (skipped an unreadable file: {os.path.basename(path)})")
            continue

        stem = f"{keyword}_{done + 1:02d}"

        pixels = np.array(img).astype("float32")
        gray = to_grayscale(pixels)
        Image.fromarray(gray).save(os.path.join(class_out, f"{stem}_grayscale.png"))

        make_flip(img).save(os.path.join(class_out, f"{stem}_aug_flip.png"))

        make_rotate(img).save(os.path.join(class_out, f"{stem}_aug_rotate.png"))

        make_bright(img).save(os.path.join(class_out, f"{stem}_aug_bright.png"))

        done += 1

    print(f"  '{keyword}': transformed {done} images -> {done * 4} new pictures "
          f"in '{class_out}/'")
    return done


def generate_augmented_dataset():
    print("\n" + "=" * 60)
    print(f"MANY IMAGES: transform {IMAGES_PER_CLASS} cats + {IMAGES_PER_CLASS} dogs")
    print("For EACH image we save: grayscale, aug_flip, aug_rotate, aug_bright")
    print("=" * 60)

    cats_done = generate_transforms_for_class("cat", IMAGES_PER_CLASS)
    dogs_done = generate_transforms_for_class("dog", IMAGES_PER_CLASS)

    total_images = cats_done + dogs_done
    total_files = total_images * 4
    print("\n" + "-" * 60)
    print(f"  TOTAL: {total_images} source images -> {total_files} new pictures")
    print(f"  Look inside '{OUTPUT_FOLDER}/cats/' and '{OUTPUT_FOLDER}/dogs/'.")
    if cats_done < IMAGES_PER_CLASS or dogs_done < IMAGES_PER_CLASS:
        print("  NOTE: fewer than 30 of a class were found. Check your folders:")
        print(f"        IMAGE_FOLDER = '{IMAGE_FOLDER}' should contain 'cats' and 'dogs'.")
    print("-" * 60)


def main():
    print("Loading one cat and one dog...")
    
    cat = load_image("cat")

    
    if cat is not None:
        pixels = show_image_is_numbers(cat)   
        show_rgb_channels(pixels)             
        show_grayscale(cat, pixels)           
        ready = preprocess(cat)               
        show_batching(ready)                  
        show_augmentation(cat)                
    else:
        print("  Skipping the single-image demo (no cat photo found).")

    
    generate_augmented_dataset()

   
    print("\n" + "=" * 60)
    print("DONE. Open the '%s' folder to see the pictures." % OUTPUT_FOLDER)
    print("=" * 60)



if __name__ == "__main__":
    main()