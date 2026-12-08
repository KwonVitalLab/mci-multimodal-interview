"""
Extract 1,024-dimensional DINOv2 embeddings for faces detected by detect_face.py.

Example:
python extract_dinov2_feature.py \
    --dets_path "/path/to/all_face_detect/VIDEO_NAME/face_detection.h5" \
    --output_path "/path/to/dinoV2_features/not_filtered/VIDEO_NAME/dinov2.csv"
"""

import numpy as np
import os
import sys
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader
import time
from typing import Sequence
from torchvision import transforms

torch.cuda.empty_cache()

pathname = os.path.dirname(sys.argv[0])
dir_name = os.path.abspath(pathname)
os.chdir(dir_name)
from io_utils import *

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)

class MaybeToTensor(transforms.ToTensor):
    """
    Convert a ``PIL Image`` or ``numpy.ndarray`` to tensor, or keep as is if already a tensor.
    """

    def __call__(self, pic):
        """
        Args:
            pic (PIL Image, numpy.ndarray or torch.tensor): Image to be converted to tensor.
        Returns:
            Tensor: Converted image.
        """
        if isinstance(pic, torch.Tensor):
            return pic
        return super().__call__(pic)

def make_normalize_transform(
    mean: Sequence[float] = IMAGENET_DEFAULT_MEAN,
    std: Sequence[float] = IMAGENET_DEFAULT_STD,
) -> transforms.Normalize:
    return transforms.Normalize(mean=mean, std=std)


# This roughly matches torchvision's preset for classification training:
#   https://github.com/pytorch/vision/blob/main/references/classification/presets.py#L6-L44
def make_classification_train_transform(
    *,
    crop_size: int = 224,
    interpolation=transforms.InterpolationMode.BICUBIC,
    hflip_prob: float = 0.5,
    mean: Sequence[float] = IMAGENET_DEFAULT_MEAN,
    std: Sequence[float] = IMAGENET_DEFAULT_STD,
):
    transforms_list = [transforms.RandomResizedCrop(crop_size, interpolation=interpolation)]
    if hflip_prob > 0.0:
        transforms_list.append(transforms.RandomHorizontalFlip(hflip_prob))
    transforms_list.extend(
        [
            MaybeToTensor(),
            make_normalize_transform(mean=mean, std=std),
        ]
    )
    return transforms.Compose(transforms_list)

# transform used in eval
IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)
def make_classification_eval_transform(
    *,
    resize_size: int = 256,
    interpolation=transforms.InterpolationMode.BICUBIC,
    crop_size: int = 224,
    mean: Sequence[float] = IMAGENET_DEFAULT_MEAN,
    std: Sequence[float] = IMAGENET_DEFAULT_STD,
) -> transforms.Compose:
    transforms_list = [
        transforms.Resize(resize_size, interpolation=interpolation),
        transforms.CenterCrop(crop_size),
        MaybeToTensor(),
        make_normalize_transform(mean=mean, std=std),
    ]
    return transforms.Compose(transforms_list)

parser = argparse.ArgumentParser(description='DINOV2 feature extraction')
parser.add_argument('--dets_path', type=str, required=True,
                    help='path to the face_detection.h5 file produced by Stage 2')
parser.add_argument('-outpath', '--output_path', type=str, required=True,
                    help='path to the output DINOv2 CSV or NumPy file')
parser.add_argument('--output_type', type=str, default='csv',
                    help='format of the output file, csv or npy')
parser.add_argument('--batch_size', type=int, default=1, help='processing batch size')
args = parser.parse_args()
parser.print_usage()

# read in dets and data
face_det_info_path = args.dets_path
# face_det_info = pd.read_hdf(face_det_info_path, 'df')
with pd.HDFStore(face_det_info_path) as store:
    face_det_info, metadata = h5load(store)
sample_rate = metadata['fs']
data_type = metadata['data_type']
data_path = metadata['data_path']
# dinov2 image encoder
device ="cuda" if torch.cuda.is_available() else "cpu"
model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
model = model.to(device)

# frame_id, face_id
# load data
num_cores = len(os.sched_getaffinity(0))
if len(args.dets_path) == 0 or (not os.path.exists(args.dets_path)):
    raise ValueError('path' + args.dets_path + ' cannot be found')
transform_eval = make_classification_eval_transform()
ds = InfFaceDataset(dets=face_det_info, data_path=data_path,
                    data_type=data_type, fs=sample_rate, transform=transform_eval)
batch_size = args.batch_size
loader = DataLoader(ds, batch_size=batch_size, num_workers=num_cores)
# extract features
output_df = ds.face_loc
dino_features = []  
loop_start = time.time()
for batch_idx, inputs in enumerate(loader):
    cycle_start = time.time()
    inputs = inputs.to(device)
    with torch.no_grad():
        scores = model.forward(inputs)
    dino_features.append(scores)
    # print out time
    one_cycle = time.time() - cycle_start
    time_elapse = time.time() - loop_start
    print("Current batch: {0:d}/{1:d}\n".format(batch_idx, loader.__len__()))
    print("Time elapsed: {:.4f}s".format(time_elapse))
dino_features = torch.cat(dino_features,dim=0)
dino_features = np.array(dino_features.cpu().numpy())

dino_df = pd.DataFrame(dino_features,columns=[f'dino_{i}' for i in range(1024)])
output_df = pd.concat([output_df, dino_df], axis=1)
# save to file
if args.output_type=='numpy':    
    np.save(args.output_path, dino_features)
else:
    #pd.DataFrame(data=dino_features).to_csv(args.output_path)
    output_df.to_csv(args.output_path)
