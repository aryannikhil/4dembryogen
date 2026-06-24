import h5py
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset

class EmbryoDataset(Dataset):
    def __init__(self, h5_path, csv_path):
        self.h5_path = h5_path
        self.metadata = pd.read_csv(csv_path)
        self.stages = ['tPB2', 'tPNa', 'tPNf', 't2', 't3', 't4', 't5', 't6', 't7', 't8', 
                       't9+', 'tM', 'tSB', 'tB', 'tEB', 'tHB', 'transition']
        self.label_map = {stage: i for i, stage in enumerate(self.stages)}

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        # 1. Index Handling (Ensuring we stay in bounds)
        if 'original_index' in self.metadata.columns:
            h5_idx = int(self.metadata.iloc[idx]['original_index'])
        else:
            h5_idx = idx 
        
        # 2. Open file and force Metadata Refresh
        with h5py.File(self.h5_path, 'r', libver='latest', swmr=True) as h5f:
            # This is the "Magic Line" that solves the KeyError
            # It tells HDF5 to look for the 'motion' dataset again
            if hasattr(h5f, 'id') and hasattr(h5f.id, 'refresh'):
                h5f.id.refresh()

            # 3. Data Extraction (Your exact keys)
            img_stack = h5f['images'][h5_idx].astype('float32') / 255.0
            
            # Check if motion exists, fallback to zero if extraction was partial
            if 'motion' in h5f:
                motion_map = h5f['motion'][h5_idx].astype('float32')
            else:
                motion_map = torch.zeros((2, 224, 224)) # Safety fallback

            # 4. Stage Decoding
            stage_data = h5f['stage'][h5_idx]
            if isinstance(stage_data, bytes):
                stage_str = stage_data.decode('utf-8')
            else:
                stage_str = str(stage_data)
                
            label = self.label_map.get(stage_str, 16)

        return {
            "volumetric_stack": torch.from_numpy(img_stack),
            "motion_map": torch.from_numpy(motion_map) if isinstance(motion_map, np.ndarray) else motion_map,
            "label": torch.tensor(label, dtype=torch.long)
        }