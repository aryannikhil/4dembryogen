import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from typing import List, Tuple, Optional

class Preprocessor:
    def __init__(self):
        # Transform for Z-stack alignment (Resize to 224x224 and convert to tensor [0.0, 1.0])
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def process(self, images: List[Image.Image], prev_plane_4: Optional[np.ndarray] = None) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Takes 7 focal plane images, aligns them, generates 2 motion channels,
        and assembles a [1, 9, 224, 224] tensor.
        
        Args:
            images: List of exactly 7 PIL images.
            prev_plane_4: The extracted Plane 4 from the previous frame in uint8 format,
                          used for computing optical flow.
                          
        Returns:
            A tuple of (assembled_9d_tensor, current_plane_4_uint8_array)
        """
        if len(images) != 7:
            raise ValueError(f"Expected exactly 7 focal plane images, got {len(images)}.")

        # 1. Z-Stack Alignment
        # Convert each image to grayscale ('L') to ensure single channel, apply transforms
        plane_tensors = []
        for img in images:
            img_gray = img.convert('L')
            # transform returns [1, 224, 224]
            plane_tensors.append(self.transform(img_gray))
        
        # Concatenate along channel dim: [7, 224, 224]
        volumetric_stack = torch.cat(plane_tensors, dim=0)
        
        # 2. Extract Plane 4 (index 3 out of 0-6)
        # Convert from float [0, 1] tensor back to numpy uint8 [0, 255] for OpenCV
        plane_4_tensor = volumetric_stack[3]
        current_plane_4 = (plane_4_tensor.numpy() * 255.0).astype(np.uint8)

        # 3. Motion Generation (Optical Flow)
        if prev_plane_4 is None:
            # If there's no previous frame, use the current frame against itself (0 motion)
            prev_plane_4 = current_plane_4
            
        # calcOpticalFlowFarneback parameters: prev, next, flow, pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, flags
        flow = cv2.calcOpticalFlowFarneback(
            prev_plane_4, 
            current_plane_4, 
            None, 
            0.5, 3, 15, 3, 5, 1.2, 0
        )
        
        # flow is (224, 224, 2). Convert to PyTorch tensor [2, 224, 224]
        motion_map = torch.from_numpy(flow).permute(2, 0, 1).float()

        # 4. Tensor Assembly
        # Stack volumetric_stack [7, 224, 224] and motion_map [2, 224, 224] into [9, 224, 224]
        assembled_tensor = torch.cat([volumetric_stack, motion_map], dim=0)

        # Add batch dimension: [1, 9, 224, 224]
        final_tensor = assembled_tensor.unsqueeze(0)

        return final_tensor, current_plane_4
