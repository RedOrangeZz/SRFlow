"""
Advanced Data Loading Pipeline for Electromagnetic Spectrum Reconstruction.
Implements multi-threaded loading, caching, and data augmentation.
"""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from typing import Tuple, List, Optional, Dict, Any
from dataclasses import dataclass
import warnings
from pathlib import Path
import random
from concurrent.futures import ThreadPoolExecutor

warnings.filterwarnings("ignore")


@dataclass
class DataLoaderConfig:
    """Configuration for data loading pipeline."""
    data_directory: str
    resolution: Tuple[int, int] = (512, 1024)
    sampling_strategy: str = "fixed"  # "fixed", "random", "adaptive"
    fixed_samples: int = 1000
    random_min: int = 800
    random_max: int = 1200
    normalization: bool = True
    augmentation: bool = True
    cache_enabled: bool = True
    cache_size: int = 100
    num_workers: int = 4
    prefetch_factor: int = 2
    pin_memory: bool = True
    persistent_workers: bool = True


class SpectrumDataAugmentation:
    """
    Data augmentation pipeline specifically designed for electromagnetic spectrum data.
    Implements physics-aware augmentations.
    """

    def __init__(self, config: DataLoaderConfig):
        self.config = config
        self.augmentation_prob = 0.5 if config.augmentation else 0.0

        # Define augmentation operations
        self.spatial_augmentations = [
            self._random_flip_horizontal,
            self._random_flip_vertical,
            self._random_rotation
        ]

        self.spectral_augmentations = [
            self._random_noise_injection,
            self._random_contrast_adjustment,
            self._random_brightness_shift
        ]

    def __call__(self, data_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Apply augmentations to all data components."""
        if random.random() < self.augmentation_prob:
            # Apply spatial augmentations (same for all channels)
            for aug in self.spatial_augmentations:
                if random.random() < 0.3:
                    for key in data_dict:
                        data_dict[key] = aug(data_dict[key])

            # Apply spectral augmentations (channel-specific)
            spectral_keys = ['power', 'eirp', 'alt']
            for aug in self.spectral_augmentations:
                if random.random() < 0.2:
                    for key in spectral_keys:
                        if key in data_dict:
                            data_dict[key] = aug(data_dict[key])

        return data_dict

    def _random_flip_horizontal(self, data: np.ndarray) -> np.ndarray:
        """Random horizontal flip."""
        return np.flip(data, axis=1) if random.random() < 0.5 else data

    def _random_flip_vertical(self, data: np.ndarray) -> np.ndarray:
        """Random vertical flip."""
        return np.flip(data, axis=0) if random.random() < 0.5 else data

    def _random_rotation(self, data: np.ndarray) -> np.ndarray:
        """Random rotation (90-degree increments)."""
        k = random.randint(0, 3)
        return np.rot90(data, k, axes=(0, 1))

    def _random_noise_injection(self, data: np.ndarray) -> np.ndarray:
        """Inject Gaussian noise while preserving signal structure."""
        noise = np.random.normal(0, 0.01, data.shape).astype(np.float32)
        return np.clip(data + noise, 0, 1)

    def _random_contrast_adjustment(self, data: np.ndarray) -> np.ndarray:
        """Random contrast adjustment."""
        alpha = random.uniform(0.9, 1.1)
        return np.clip(alpha * data, 0, 1)

    def _random_brightness_shift(self, data: np.ndarray) -> np.ndarray:
        """Random brightness shift."""
        beta = random.uniform(-0.05, 0.05)
        return np.clip(data + beta, 0, 1)


class SpectrumDataCache:
    """
    LRU Cache for spectrum data to speed up training.
    """

    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.cache = {}
        self.access_order = []

    def __contains__(self, key: str) -> bool:
        return key in self.cache

    def __getitem__(self, key: str) -> Any:
        """Get item and update access order."""
        if key in self.cache:
            # Update access order
            self.access_order.remove(key)
            self.access_order.append(key)
            return self.cache[key]
        raise KeyError(f"Key {key} not found in cache")

    def __setitem__(self, key: str, value: Any):
        """Set item with LRU eviction if needed."""
        if key in self.cache:
            # Update existing
            self.access_order.remove(key)
        elif len(self.cache) >= self.max_size:
            # Evict least recently used
            lru_key = self.access_order.pop(0)
            del self.cache[lru_key]

        self.cache[key] = value
        self.access_order.append(key)

    def clear(self):
        """Clear the cache."""
        self.cache.clear()
        self.access_order.clear()


class ElectromagneticSpectrumDataset(Dataset):
    """
    Advanced dataset for electromagnetic spectrum reconstruction.
    Supports multiple sampling strategies and data augmentation.
    """

    def __init__(self, config: DataLoaderConfig, phase: str = "train",
                 map_indices: Optional[List[int]] = None):
        super().__init__()
        self.config = config
        self.phase = phase
        self.map_indices = map_indices

        # Initialize augmentation
        self.augmentation = SpectrumDataAugmentation(config) if phase == "train" else None

        # Initialize cache
        self.cache = SpectrumDataCache(config.cache_size) if config.cache_enabled else None

        # Thread pool for parallel loading
        self.thread_pool = ThreadPoolExecutor(max_workers=config.num_workers)

        # Discover and validate data
        self._discover_data_files()
        self._split_dataset()

        print(f"Initialized {phase} dataset with {len(self.file_ids)} samples")
        print(f"Resolution: {config.resolution}, Sampling: {config.sampling_strategy}")
        print(f"Augmentation: {config.augmentation}, Cache: {config.cache_enabled}")

    def _discover_data_files(self):
        """Discover and validate all data files in the directory."""
        data_path = Path(self.config.data_directory)
        if not data_path.exists():
            raise RuntimeError(f"Data directory not found: {self.config.data_directory}")

        # Find all time step directories
        self.all_file_ids = sorted([
            d.name for d in data_path.iterdir()
            if d.is_dir() and d.name.isdigit()
        ])

        if not self.all_file_ids:
            raise RuntimeError(f"No valid data directories found in {self.config.data_directory}")

        print(f"Discovered {len(self.all_file_ids)} time steps in dataset")

    def _split_dataset(self):
        """Split dataset into train/val/test based on configuration."""
        total_samples = len(self.all_file_ids)

        if self.map_indices is not None:
            # Use provided indices
            self.file_ids = [self.all_file_ids[i] for i in self.map_indices
                             if 0 <= i < total_samples]
        else:
            # Random split with fixed seed
            np.random.seed(42)
            indices = np.arange(total_samples)
            np.random.shuffle(indices)

            train_end = int(total_samples * 0.8)
            val_end = int(total_samples * 0.9)

            if self.phase == "train":
                selected_indices = indices[:train_end]
            elif self.phase == "val":
                selected_indices = indices[train_end:val_end]
            elif self.phase == "test":
                selected_indices = indices[val_end:]
            else:
                raise ValueError(f"Invalid phase: {self.phase}")

            self.file_ids = [self.all_file_ids[i] for i in sorted(selected_indices)]

    def __len__(self) -> int:
        return len(self.file_ids)

    def _load_spectrum_image(self, file_path: Path, data_type: str) -> np.ndarray:
        """Load and preprocess a spectrum image."""
        cache_key = f"{file_path}_{data_type}"

        # Check cache first
        if self.cache is not None and cache_key in self.cache:
            return self.cache[cache_key].copy()

        # Load from disk
        if not file_path.exists():
            warnings.warn(f"File not found: {file_path}, returning zeros")
            data = np.zeros(self.config.resolution, dtype=np.float32)
        else:
            try:
                # Load as grayscale
                data = cv2.imread(str(file_path), cv2.IMREAD_GRAYSCALE)
                if data is None:
                    raise ValueError(f"Failed to load image: {file_path}")

                # Resize to target resolution
                if data.shape != self.config.resolution:
                    data = cv2.resize(data, (self.config.resolution[1], self.config.resolution[0]),
                                      interpolation=cv2.INTER_LINEAR)

                data = data.astype(np.float32)

            except Exception as e:
                warnings.warn(f"Error loading {file_path}: {e}")
                data = np.zeros(self.config.resolution, dtype=np.float32)

        # Cache the result
        if self.cache is not None:
            self.cache[cache_key] = data.copy()

        return data

    def _generate_sampling_mask(self) -> np.ndarray:
        """Generate sampling mask based on strategy."""
        height, width = self.config.resolution

        if self.config.sampling_strategy == "fixed":
            num_samples = self.config.fixed_samples
        elif self.config.sampling_strategy == "random":
            num_samples = np.random.randint(self.config.random_min, self.config.random_max + 1)
        elif self.config.sampling_strategy == "adaptive":
            # Adaptive sampling based on image content (placeholder)
            num_samples = int(height * width * 0.01)  # 1% of pixels
        else:
            # No sampling
            return np.ones((height, width), dtype=np.float32)

        # Limit samples to total pixels
        total_pixels = height * width
        num_samples = min(num_samples, total_pixels)

        # Create mask
        mask = np.zeros((height, width), dtype=np.float32)
        flat_indices = np.random.choice(total_pixels, num_samples, replace=False)
        rows = flat_indices // width
        cols = flat_indices % width
        mask[rows, cols] = 1.0

        return mask

    def _normalize_data(self, data: np.ndarray) -> np.ndarray:
        """Normalize data to [0, 1] range."""
        if not self.config.normalization:
            return data

        min_val = np.min(data)
        max_val = np.max(data)

        if max_val == min_val:
            # Constant array
            return np.full_like(data, 0.5, dtype=np.float32)

        return (data - min_val) / (max_val - min_val)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load and process a single data sample."""
        file_id = self.file_ids[idx]
        data_dir = Path(self.config.data_directory) / file_id

        # Load all data components in parallel
        data_types = ['power', 'eirp', 'alt', 'target']
        loaded_data = {}

        # Submit loading tasks to thread pool
        futures = {}
        for data_type in data_types:
            file_path = data_dir / f"{file_id}_{data_type}.png"
            future = self.thread_pool.submit(self._load_spectrum_image, file_path, data_type)
            futures[data_type] = future

        # Collect results
        for data_type, future in futures.items():
            loaded_data[data_type] = future.result()

        # Apply augmentations for training phase
        if self.augmentation is not None:
            loaded_data = self.augmentation(loaded_data)

        # Generate sampling mask
        sampling_mask = self._generate_sampling_mask()

        # Process input channels (sampled)
        input_channels = []
        for data_type in ['power', 'eirp', 'alt']:
            data = loaded_data[data_type]
            normalized = self._normalize_data(data)
            sampled = normalized * sampling_mask

            # Convert to tensor
            tensor = torch.from_numpy(sampled).unsqueeze(0).float()
            input_channels.append(tensor)

        # Stack input channels
        inputs_tensor = torch.cat(input_channels, dim=0)

        # Process ground truth channels (full, not sampled)
        gt_channels = []
        for data_type in ['power', 'eirp', 'alt']:
            data = loaded_data[data_type]
            normalized = self._normalize_data(data)
            tensor = torch.from_numpy(normalized).unsqueeze(0).float()
            gt_channels.append(tensor)

        # Stack GT channels
        gt_tensor = torch.cat(gt_channels, dim=0)

        # Process target matrix
        target_data = loaded_data['target']
        normalized_target = self._normalize_data(target_data)
        target_tensor = torch.from_numpy(normalized_target).unsqueeze(0).float()

        return inputs_tensor, gt_tensor, target_tensor

    def get_dataloader(self, **kwargs) -> DataLoader:
        """Create a DataLoader for this dataset."""
        dataloader_kwargs = {
            'batch_size': self.config.batch_size,
            'num_workers': self.config.num_workers,
            'pin_memory': self.config.pin_memory,
            'persistent_workers': self.config.persistent_workers,
            'prefetch_factor': self.config.prefetch_factor,
        }

        # Update with provided kwargs
        dataloader_kwargs.update(kwargs)

        # Add shuffling for training
        if self.phase == "train":
            dataloader_kwargs['shuffle'] = True
            dataloader_kwargs['drop_last'] = True

        return DataLoader(self, **dataloader_kwargs)

    def close(self):
        """Clean up resources."""
        self.thread_pool.shutdown(wait=True)
        if self.cache is not None:
            self.cache.clear()


def create_data_loaders(config: DataLoaderConfig) -> Dict[str, DataLoader]:
    """
    Create train, validation, and test data loaders.

    Returns:
        Dictionary containing 'train', 'val', and 'test' dataloaders
    """
    datasets = {}
    dataloaders = {}

    for phase in ['train', 'val', 'test']:
        dataset = ElectromagneticSpectrumDataset(config, phase=phase)
        datasets[phase] = dataset
        dataloaders[phase] = dataset.get_dataloader()

    return dataloaders, datasets