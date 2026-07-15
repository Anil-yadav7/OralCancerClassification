import os
import random
import shutil
from pathlib import Path
from collections import defaultdict

def create_patient_disjoint_split(raw_data_dir, output_dir, train_ratio=0.7, val_ratio=0.2, seed=42):
    """
    Groups ORCHID folders by unique patient IDs to guarantee a patient-disjoint split,
    preventing any data leakage across train, validation, and test datasets.
    """
    random.seed(seed)
    raw_path = Path(raw_data_dir)
    out_path = Path(output_dir)
    classes = ['normal', 'osmf', 'wdoscc', 'mdoscc', 'pdoscc']
    print(f" {raw_path} to {out_path}")
    for cls in classes:
        cls_raw_dir = raw_path / cls
        if not cls_raw_dir.exists():
            print(f"Warning: Folder {cls_raw_dir} not found. Skipping.")
            continue
        patient_folders = defaultdict(list)

        for folder in cls_raw_dir.iterdir():
            # print(folder)
            if folder.is_dir() and folder.name.startswith('o-'):
                parts = folder.name.split('-')
                if (len(parts)>=4):
                    patient_id= parts[3]
                    patient_folders[patient_id].append(folder)
                else:
                    patient_folders[folder.name].append(folder)
        unique_patients = list(patient_folders.keys())
        
        random.shuffle(unique_patients)
        # print(unique_patients)
        total_patients = len(unique_patients)
        train_end = int(total_patients * train_ratio)
        val_end = train_end + int(total_patients * val_ratio)
        train_patients = unique_patients[:train_end]
        val_patients = unique_patients[train_end:val_end]
        test_patients = unique_patients[val_end:]
        def copy_image(patients_list,split_name):
            for p_id in patients_list:
               
                for folder in patient_folders[p_id]:
                    dest_folder = out_path/split_name/cls/folder.name
                    
                    dest_folder.mkdir(parents=True, exist_ok=True)
                    for img_file in folder.glob('*.png'):
                        shutil.copy2(img_file, dest_folder / img_file.name)
        copy_image(train_patients, 'train')
        copy_image(val_patients, 'val')
        copy_image(test_patients, 'test')                    
        # print("tp :",total_patients,"tr :",train_end,"val : ",val_end)
create_patient_disjoint_split("data/raw", "data/output_dir", train_ratio=0.7, val_ratio=0.2, seed=42)