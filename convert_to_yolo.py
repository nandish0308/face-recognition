import os
import xml.etree.ElementTree as ET
import glob

def convert_voc_to_yolo(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    # Get image dimensions
    size = root.find('size')
    if size is None:
        return False
    
    w_image = float(size.find('width').text)
    h_image = float(size.find('height').text)

    # Prepare YOLO annotations
    yolo_annotations = []
    
    # We map all license plates to class '0'
    class_id = 0

    for obj in root.findall('object'):
        xmlbox = obj.find('bndbox')
        if xmlbox is None:
            continue
            
        xmin = float(xmlbox.find('xmin').text)
        xmax = float(xmlbox.find('xmax').text)
        ymin = float(xmlbox.find('ymin').text)
        ymax = float(xmlbox.find('ymax').text)

        # YOLO format conversion (x_center, y_center, width, height)
        x_center = (xmin + xmax) / 2.0
        y_center = (ymin + ymax) / 2.0
        w = xmax - xmin
        h = ymax - ymin

        # Normalize coordinates between 0 and 1
        x_center /= w_image
        y_center /= h_image
        w /= w_image
        h /= h_image

        yolo_annotations.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")

    # Output txt file, save in same directory replacing .xml with .txt
    txt_file = os.path.splitext(xml_file)[0] + '.txt'
    with open(txt_file, 'w') as f:
        f.write('\n'.join(yolo_annotations))
        
    return True

def main():
    # Set the directory containing the 'archive' folder
    # Assuming script is run from /Users/dhaval/Desktop/face-detection
    dataset_dir = 'archive'

    # Find all XML files recursively inside 'archive'
    xml_pattern = os.path.join(dataset_dir, '**', '*.xml')
    xml_files = glob.glob(xml_pattern, recursive=True)

    print(f"Found {len(xml_files)} XML files. Starting conversion to YOLO format...")

    success_count = 0
    for xml_file in xml_files:
        try:
            if convert_voc_to_yolo(xml_file):
                success_count += 1
        except Exception as e:
            print(f"Error converting {xml_file}: {e}")

    print(f"Conversion completed successfully for {success_count}/{len(xml_files)} files.")

if __name__ == '__main__':
    main()
