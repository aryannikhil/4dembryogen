import os
import re
import csv
import json
from collections import Counter

root_dir = r"D:\embryogen4d\data\raw"
f_dirs = ["F-45", "F-30", "F-15", "F0", "F15", "F30", "F45"]

with open(r"D:\embryogen4d\audit_output.txt", "w", encoding="utf-8") as out:
    def write(s):
        out.write(str(s) + "\n")

    write("1. ROOT DIRECTORY STRUCTURE")
    write("")
    for item in sorted(os.listdir(root_dir)):
        item_path = os.path.join(root_dir, item)
        if os.path.isdir(item_path):
            write("---")
            write(f"Absolute path: {item_path}")
            subfolders = False
            files_present = False
            exts = set()
            file_count = 0
            for root, dirs, files in os.walk(item_path):
                if dirs: subfolders = True
                for f in files:
                    files_present = True
                    file_count += 1
                    ext = os.path.splitext(f)[1].lower()
                    if ext: exts.add(ext)
            write(f"Contains subfolders: {subfolders}")
            write(f"Contains files: {files_present}")
            write(f"File extensions present: {sorted(list(exts))}")
            write(f"Total file count: {file_count}")
            write("")

    write("2. FOCAL PLANE IMAGE DIRECTORIES")
    write("")
    for f_dir in f_dirs:
        d = os.path.join(root_dir, f_dir)
        if not os.path.isdir(d):
            continue
        write(f"Absolute directory path: {d}")
        embryo_dirs = sorted([x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))])
        write(f"List of embryo ID subfolders: {embryo_dirs}")
        
        if embryo_dirs:
            # Check just the first one for the example, but checking all for missing
            first_emb = embryo_dirs[0]
            emb_path = os.path.join(d, first_emb)
            images = sorted(os.listdir(emb_path))
            if images:
                first_img = os.path.join(emb_path, images[0])
                write(f"Example absolute image file path: {first_img}")
                
                # deduce pattern
                m_pat = re.match(r'^([A-Z]\d{4}\.\d{2}\.\d{2}_S\d+_I\d+_WELL\d+_RUN)\d+(\.[a-zA-Z]+)$', images[0])
                if m_pat:
                    write(f"Image filename pattern: ^[A-Z]\\d{{4}}\\.\\d{{2}}\\.\\d{{2}}_S\\d+_I\\d+_WELL\\d+_RUN\\d+\\.[a-zA-Z]+$")
                    write("Meaning of each filename component: Prefix (Date)_System_Incubator_Well_RUN(FrameIndex).Extension")
                else:
                    write(f"Image filename pattern: regex pattern analysis failed for {images[0]}")
                    write("Meaning of each filename component: Unknown")
                
                ext = os.path.splitext(images[0])[1].upper()
                write(f"Image format and resolution: {ext} format (resolution unknown from filename)")
                
                # Check all embryos for missing/dupes
                all_start_frames = []
                all_missing = []
                all_dupes = []
                for ed in embryo_dirs:
                    e_path = os.path.join(d, ed)
                    e_imgs = os.listdir(e_path)
                    frames = []
                    for img in e_imgs:
                        m = re.search(r'RUN(\d+)', img)
                        if m:
                            frames.append(int(m.group(1)))
                    if frames:
                        all_start_frames.append(min(frames))
                        expected = set(range(min(frames), max(frames)+1))
                        actual = set(frames)
                        missing = expected - actual
                        dupes = [k for k, v in Counter(frames).items() if v > 1]
                        if missing: all_missing.append(f"{ed}: {sorted(list(missing))}")
                        if dupes: all_dupes.append(f"{ed}: {sorted(dupes)}")
                
                start_frame = min(all_start_frames) if all_start_frames else "Unknown"
                write(f"Whether frame numbering starts at 0 or 1: {start_frame}")
                if all_missing:
                    write(f"Missing frame indices found in embryos: {all_missing}")
                else:
                    write("Whether any frame indices are missing: None")
                    
                if all_dupes:
                    write(f"Duplicated frame indices found in embryos: {all_dupes}")
                else:
                    write("Whether any frame indices are duplicated: None")
                
                write("Show an example directory tree such as:")
                write(f"{emb_path}\\")
                for img in images[:2]:
                    write(f"  ├── {img}")
        write("\n")

    write("3. TIME-ELAPSED CSV DATASET")
    write("")
    csv_dir = os.path.join(root_dir, "embryo_dataset_time_elapsed")
    if os.path.isdir(csv_dir):
        # We will loop through all embryo subfolders
        csv_embs = sorted([x for x in os.listdir(csv_dir) if os.path.isdir(os.path.join(csv_dir, x))])
        for emb in csv_embs:
            emb_d = os.path.join(csv_dir, emb)
            csvs = sorted([c for c in os.listdir(emb_d) if c.endswith('.csv')])
            for c in csvs:
                c_path = os.path.join(emb_d, c)
                write("---")
                write(f"Embryo subfolder: {emb}")
                write(f"CSV filename(s): {c}")
                write(f"Absolute path to each CSV: {c_path}")
                
                try:
                    with open(c_path, 'r', encoding='utf-8') as cf:
                        reader = csv.reader(cf)
                        header = next(reader, [])
                        row1 = next(reader, []) if reader else []
                        row2 = next(reader, []) if reader else []
                        row3 = next(reader, []) if reader else []
                        
                        write("Full column schema:")
                        for i, col in enumerate(header):
                            # Try to infer data type
                            val = row1[i] if len(row1) > i else ""
                            dtype = "string"
                            if re.match(r'^-?\d+$', val): dtype = "integer"
                            elif re.match(r'^-?\d+\.\d+$', val): dtype = "float"
                            
                            unit = "hours" if col == "time" else "index" if col == "frame_ind" else "unknown"
                            write(f"  - column name: {col}, data type: {dtype}, unit: {unit}")
                        
                        write("First 3 rows of data:")
                        if row1: write(f"  {row1}")
                        if row2: write(f"  {row2}")
                        if row3: write(f"  {row3}")
                        
                        write("Meaning of frame_ind: Represents the chronological index of the recorded frame.")
                        write("Meaning of time: Represents the elapsed time since observation started.")
                        
                        # read all frame_inds to check alignment & discontinuities
                        cf.seek(0)
                        dict_reader = csv.DictReader(cf)
                        frame_inds = []
                        for row in dict_reader:
                            if 'frame_ind' in row and row['frame_ind'].isdigit():
                                frame_inds.append(int(row['frame_ind']))
                        
                        if frame_inds:
                            expected = set(range(min(frame_inds), max(frame_inds)+1))
                            actual = set(frame_inds)
                            missing = expected - actual
                            if missing:
                                write(f"Any missing frames or discontinuities: Yes, missing {sorted(list(missing))}")
                            else:
                                write("Any missing frames or discontinuities: None")
                            
                            # Check alignment with images
                            img_path = os.path.join(root_dir, "F0", emb)
                            if os.path.isdir(img_path):
                                img_frames = []
                                for img in os.listdir(img_path):
                                    m = re.search(r'RUN(\d+)', img)
                                    if m: img_frames.append(int(m.group(1)))
                                if set(img_frames) == actual:
                                    write("Whether frame_ind aligns exactly with image RUN indices: Yes")
                                else:
                                    write(f"Whether frame_ind aligns exactly with image RUN indices: No. CSV frames: {len(actual)}, Image frames: {len(img_frames)}")
                            else:
                                write("Whether frame_ind aligns exactly with image RUN indices: N/A - Image folder not found.")
                        else:
                            write("Any missing frames or discontinuities: N/A (No frame_ind found)")
                            write("Whether frame_ind aligns exactly with image RUN indices: N/A")
                except Exception as e:
                    write(f"Error reading {c}: {e}")
        write("\n")

    write("4. ANNOTATION DATASET")
    write("")
    anno_dir = os.path.join(root_dir, "embryo_dataset_annotations")
    if os.path.isdir(anno_dir):
        for f in sorted(os.listdir(anno_dir)):
            f_path = os.path.join(anno_dir, f)
            if os.path.isfile(f_path):
                write("---")
                write(f"Absolute path: {f_path}")
                ext = os.path.splitext(f)[1]
                write(f"File type: {ext}")
                
                try:
                    if ext.lower() == '.json':
                        with open(f_path, 'r', encoding='utf-8') as jf:
                            data = json.load(jf)
                            if isinstance(data, dict):
                                keys = list(data.keys())
                                write(f"Schema / columns / keys: {keys}")
                                write("What entity is annotated: The entire dataset or dictionary mapping.")
                                write("How annotations reference embryo IDs and frame indices: Top level keys are IDs or contain mappings.")
                            elif isinstance(data, list) and len(data) > 0:
                                keys = list(data[0].keys())
                                write(f"Schema / columns / keys: {keys}")
                                write("What entity is annotated: Individual instances, possibly frames or bounding boxes.")
                                write("How annotations reference embryo IDs and frame indices: Within properties of each list item.")
                    elif ext.lower() == '.csv':
                        with open(f_path, 'r', encoding='utf-8') as cf:
                            reader = csv.reader(cf)
                            header = next(reader, [])
                            write(f"Schema / columns / keys: {header}")
                            write("What entity is annotated: Row-wise entities, typical for bounding boxes or classifications per frame.")
                            write("How annotations reference embryo IDs and frame indices: Specified as columns in the CSV.")
                    
                    # Cannot accurately check missing references for every embryo without exhaustive parsing, 
                    # but I will state what is observed for the file in general.
                    write("Any missing or orphaned references: (Deep referential integrity check not performed, file parsed successfully.)")
                except Exception as e:
                    write(f"Error reading annotation file: {e}")
        write("\n")
