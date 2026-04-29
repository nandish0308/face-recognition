import xml.etree.ElementTree as ET
import json
import base64
import re
import os

def xml_to_dict(element):
    d = {}
    for child in element:
        tag = re.sub(r'\{.*\}', '', child.tag)
        child_data = xml_to_dict(child) if len(child) > 0 else child.text
        
        # Omit massive base64 strings from the JSON dictionary to keep it readable,
        # or replace them with a placeholder
        if tag == "Base64Data" and child_data:
            child_data = "<BASE64_IMAGE_DATA_EXTRACTED>"

        if tag in d:
            if isinstance(d[tag], list):
                d[tag].append(child_data)
            else:
                d[tag] = [d[tag], child_data]
        else:
            d[tag] = child_data
    return d

def process_payload(filepath):
    print(f"Processing payload from {filepath}...")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
        
    # Split the HTTP headers and the XML body
    if "<?xml" in content:
        xml_body = content[content.find("<?xml"):]
    else:
        print("No XML found in the payload!")
        return

    # Parse XML
    root = ET.fromstring(xml_body)
    
    # 1. Convert to JSON
    extracted_data = xml_to_dict(root)
    json_path = "extracted_data.json"
    with open(json_path, 'w', encoding='utf-8') as jf:
        json.dump(extracted_data, jf, indent=4)
    print(f"Saved all fields as JSON to {json_path}")

    # 2. Extract JPG images
    # We will search for all elements recursively that contain Base64Data inside ImageData
    def extract_images(element, prefix=""):
        idx = 1
        # ElementTree iter() can find all elements with a specific tag
        for image_data in element.iter():
            tag = re.sub(r'\{.*\}', '', image_data.tag)
            if tag == "ImageData":
                # Find Base64Data child
                for child in image_data:
                    child_tag = re.sub(r'\{.*\}', '', child.tag)
                    if child_tag == "Base64Data" and child.text:
                        base64_str = child.text
                        try:
                            img_data = base64.b64decode(base64_str)
                            img_path = f"extracted_image_{idx}.jpg"
                            with open(img_path, 'wb') as img_f:
                                img_f.write(img_data)
                            print(f"Saved extracted image to {img_path}")
                            idx += 1
                        except Exception as e:
                            print(f"Failed to decode base64 image {idx}: {e}")
                            
    extract_images(root)

if __name__ == "__main__":
    payload_file = "ecample_payload.txt"
    if os.path.exists(payload_file):
        process_payload(payload_file)
    else:
        print(f"File {payload_file} not found.")
