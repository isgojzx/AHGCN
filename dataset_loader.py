import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
import json
import os
import logging
import random

logger = logging.getLogger(__name__)

IMAGE_SIZE = 128

FLIP_IDX = [
    16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
    27, 28, 29, 30,
    35, 34, 33, 32, 31,
    45, 44, 43, 42, 47, 46, 39, 38, 37, 36, 41, 40,
    54, 53, 52, 51, 50, 49, 48, 59, 58, 57, 56, 55,
    64, 63, 62, 61, 60, 67, 66, 65,
]

class CASME2Dataset(Dataset):
    def __init__(self, txt_file, transform=None, augment=False, flip_prob=0.5, brightness=(0.8, 1.2)):
        self.sequence_paths = []
        self.landmark_paths = []
        self.flow_paths = []
        self.labels = []

        self.sequence_list = []
        self.transform = transform
        self.augment = augment
        self.flip_prob = flip_prob
        self.brightness = brightness

        self.root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(txt_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue

                parts = line.strip().split(';')
                if len(parts) != 5:
                    logger.warning(f"Line {line_num}: invalid format, expected 5 fields, got {len(parts)}")
                    continue

                try:
                    label_id = int(parts[0])
                    frames_path = os.path.join(self.root_dir, parts[1].strip())
                    landmarks_paths = [os.path.join(self.root_dir, p.strip()) for p in parts[2].split('|') if p.strip().lower() != 'none']
                    flow_paths = [os.path.join(self.root_dir, p.strip()) for p in parts[3].split('|') if p.strip().lower() != 'none']
                    onehot = [float(x) for x in parts[4].split(',')]
                    if not os.path.exists(frames_path):
                        print(f"Sequence file does not exist: {frames_path}")
                        continue

                    self.sequence_paths.append(frames_path)
                    self.landmark_paths.append(landmarks_paths)
                    self.flow_paths.append(flow_paths)
                    self.labels.append(onehot)

                    self.sequence_list.append({
                        'label_id': label_id,
                        'frames_path': frames_path,
                        'landmarks_paths': landmarks_paths,
                        'flow_paths': flow_paths,
                        'onehot': onehot
                    })

                except Exception as e:
                    logger.warning(f"Error parsing line {line_num}: {str(e)}")
                    continue

        logger.info(f"From {txt_file}, loaded {len(self.sequence_list)} sequences")

    def __len__(self):
        return len(self.sequence_list)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        info = self.sequence_list[idx]

        try:
            images = np.load(info['frames_path'])
            if len(images.shape) == 3:
                images = np.expand_dims(images, axis=1)
            images = torch.from_numpy(images).float()
        except Exception as e:
            logger.error(f"Failed to load image sequence {info['frames_path']}: {str(e)}")
            images = torch.zeros(32, 1, 128, 128)

        landmarks_list = []
        for path in info['landmarks_paths']:
            try:
                with open(path, 'r') as f:
                    data = json.load(f)
                    points = np.array(data['landmarks'] if isinstance(data, dict) and 'landmarks' in data else data, dtype=np.float32)
                    points[:, 0] /= 128.0
                    points[:, 1] /= 128.0
                    landmarks_list.append(torch.from_numpy(points))
            except Exception as e:
                logger.warning(f"Failed to load landmarks {path}: {str(e)}")
                landmarks_list.append(torch.zeros(68,2))

        landmarks = torch.stack(landmarks_list, dim=0)

        flows_list = []
        for path in info['flow_paths']:
            try:
                flow_data = np.load(path)
                flow = flow_data['flow'].astype(np.float32)
                if flow.ndim == 3 and flow.shape[2] == 2:
                    if flow.shape[:2] != (128, 128):
                        flow = np.stack([
                            cv2.resize(flow[:, :, 0], (128, 128)),
                            cv2.resize(flow[:, :, 1], (128, 128))
                        ], axis=0)
                    else:
                        flow = np.transpose(flow, (2, 0, 1))
                else:
                    logger.warning(f"Unexpected optical flow format {path}, shape: {flow.shape}")
                    flow = np.zeros((2, 128, 128), dtype=np.float32)
                flows_list.append(torch.from_numpy(flow) / 20.0)
            except Exception as e:
                logger.warning(f"Failed to load optical flow {path}: {str(e)}")
                flows_list.append(torch.zeros(2, 128, 128))

        flows = torch.stack(flows_list, dim=0)
        label = torch.tensor(info['label_id'], dtype=torch.long)

        if self.augment:
            images, landmarks, flows = self._augment(images, landmarks, flows)

        if self.transform:
            images = self.transform(images)

        return images, landmarks, flows, label

    def _augment(self, images, landmarks, flows):
        if random.random() < self.flip_prob:
            images = torch.flip(images, dims=[-1])
            flows = torch.flip(flows, dims=[-1])
            flows[:, 0] = -flows[:, 0]
            landmarks = landmarks.clone()
            landmarks[..., 0] = 1.0 - 1.0 / IMAGE_SIZE - landmarks[..., 0]
            landmarks = landmarks[:, FLIP_IDX]

        factor = random.uniform(self.brightness[0], self.brightness[1])
        images = (images * factor).clamp(0.0, 1.0)

        return images, landmarks, flows