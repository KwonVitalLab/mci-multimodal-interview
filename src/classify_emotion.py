import numpy as np
import scipy.io as sio
import os, sys, cv2
from PIL import Image
import argparse
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torchvision
from torch.utils.data import DataLoader

from skimage import io
from skimage.transform import resize
import time
import cv2
import csv
from tqdm import tqdm

pathname = os.path.dirname(sys.argv[0])
dir_name = os.path.abspath(pathname)
os.chdir(dir_name)
sys.path.append('../Emotions')
import transforms as transforms
from models.vgg import vgg19
from io_utils import *

parser = argparse.ArgumentParser(description='Emotion Recognition')
parser.add_argument('-path', '--model_path', type=str, default='../weights/Affectnet_test_model.v1_128_lr0-01',
                    help='path to weights of the emotion model')
parser.add_argument('--network', type=str, default='vgg19',
                    help='Backbone network vgg19')  # more option to be added
parser.add_argument('--dets_path', type=str, default='../Results/face_detection.h5',
                    help='path to weights of the emotion model')
parser.add_argument('-outpath', '--output_path',  default="../Results/emotion.csv",
                    help='path to the output csv/hdf5 file')
parser.add_argument('--output_type', type=str, default='csv',
                    help='format of the output file, csv or h5')
parser.add_argument('--cpu', action="store_true",
                    default=False, help='Use cpu inference')
parser.add_argument('--ftype', dest='feature_type', type=str, default='emotion',
                    help='feature type to extract, emotions or embeddings')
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
# load emotion model
model_path = args.model_path
if args.network == 'vgg19':
    enet = vgg19()
    enet.classifier = nn.Sequential(nn.Linear(4608, 512), nn.ReLU(inplace=True), nn.Dropout(p=0.5),
                                    nn.Linear(512, 7))
    checkpoint = torch.load(model_path)
    enet.load_state_dict(checkpoint['net'])
    transform_test = transforms.Compose([
        transforms.TenCrop(112),
        transforms.Lambda(lambda crops: torch.stack(
            [transforms.ToTensor()(crop) for crop in crops])),
    ])
enet.cuda()
enet.eval()

# frame_id, face_id
# load data
num_cores = len(os.sched_getaffinity(0))
if len(args.dets_path) == 0 or (not os.path.exists(args.dets_path)):
    raise ValueError('path' + args.dets_path + ' cannot be found')
ds = InfFaceDataset(dets=face_det_info, data_path=data_path,
                    data_type=data_type, fs=sample_rate, transform=transform_test)
if args.cpu:
    loader = DataLoader(ds, batch_size=1, num_workers=num_cores)
else:
    batch_size = 32
    loader = DataLoader(ds, batch_size=batch_size, num_workers=num_cores)
# recognize emotions
output_df = ds.face_loc
emotions = []  # 'Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise'
loop_start = time.time()
for batch_idx, inputs in enumerate(loader):
    cycle_start = time.time()
    bs, ncrops, c, h, w = np.shape(inputs)
    inputs = inputs.view(-1, c, h, w)
    inputs = inputs.cuda()
    inputs = Variable(inputs)
    with torch.no_grad():
        outputs = enet(inputs)
        outputs_avg = outputs.view(bs, ncrops, -1).mean(1)  # avg over crops
        if args.feature_type == 'emotion':
            score = F.softmax(outputs_avg, dim=1)
        else:
            score = outputs_avg
    # save results
    for s in score:
        emotions.append(s.cpu().numpy())
    # print out time
    one_cycle = time.time() - cycle_start
    time_elapse = time.time() - loop_start
    print("Current batch: {0:d}/{1:d}\n".format(batch_idx, loader.__len__()))
    print("Time elapsed: {:.4f}s".format(time_elapse))
output_df['emotions'] = emotions
# save to file
if args.output_type=='h5':    
    h5store(args.output_path, output_df, **metadata)
else:
    output_df.to_csv(args.output_path)
