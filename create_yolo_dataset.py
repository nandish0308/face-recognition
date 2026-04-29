import os
import glob
import random
import shutil

def create_directory_structure(base_dir):
    folders = [
        'images/train',
        'images/val',
        'labels/train',
        'labels/val'
    ]
    for folder in folders:
        os.makedirs(os.path.join(base_dir, folder), exist_ok=True)

def main():
    source_dir = 'archive'
    yolo_dir = 'yolo_dataset'
    split_ratio = 0.8  # 80% train, 20% validation

    print(f"Creating YOLO directory structure in '{yolo_dir}'...")
    create_directory_structure(yolo_dir)

    # Find all .txt files in the source directory
    txt_files = glob.glob(os.path.join(source_dir, '**', '*.txt'), recursive=True)
    
    dataset_pairs = []
    valid_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    
    for txt_path in txt_files:
        base_path = os.path.splitext(txt_path)[0]
        # Find the image file
        img_path = None
        for ext in valid_extensions:
            if os.path.exists(base_path + ext):
                img_path = base_path + ext
                break
        
        if img_path:
            dataset_pairs.append((img_path, txt_path))

    print(f"Found {len(dataset_pairs)} image-label pairs.")
    
    # Shuffle and split
    random.seed(42)
    random.shuffle(dataset_pairs)
    
    split_idx = int(len(dataset_pairs) * split_ratio)
    train_pairs = dataset_pairs[:split_idx]
    val_pairs = dataset_pairs[split_idx:]
    
    print(f"Splitting into {len(train_pairs)} training and {len(val_pairs)} validation samples.")

    def copy_pairs(pairs, split_name):
        for img_path, txt_path in pairs:
            # We copy files rather than move them so that the orginal is untouched.
            img_filename = os.path.basename(img_path)
            txt_filename = os.path.basename(txt_path)
            
            # To handle potentially duplicate filenames from different subfolders, prefix with their parent folder string
            prefix = os.path.basename(os.path.dirname(img_path)) + "_"
            safe_img_filename = prefix + img_filename
            safe_txt_filename = prefix + txt_filename
            
            shutil.copy2(img_path, os.path.join(yolo_dir, 'images', split_name, safe_img_filename))
            shutil.copy2(txt_path, os.path.join(yolo_dir, 'labels', split_name, safe_txt_filename))

    print("Copying training files...")
    copy_pairs(train_pairs, 'train')
    
    print("Copying validation files...")
    copy_pairs(val_pairs, 'val')
    
    # Create dataset.yaml
    abs_yolo_dir = os.path.abspath(yolo_dir)
    yaml_content = f"""path: {abs_yolo_dir} # dataset root dir
train: images/train  # train images
val: images/val  # val images

# Classes
names:
  0: license_plate
"""
    yaml_path = os.path.join(yolo_dir, 'dataset.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
        
    print(f"\nSuccess! '{yaml_path}' created for YOLO training.")

if __name__ == '__main__':
    main()
