import argparse
import pandas as pd
import os
import sys
import time
from tqdm import tqdm
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms

pathname = os.path.dirname(sys.argv[0])
dir_name = os.path.abspath(pathname)
os.chdir(dir_name)
sys.path.append('../')
from JAANet import network
from JAANet import pre_process as prep
from io_utils import *

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # Model configuration.
    parser.add_argument('--gpu_id', type=str, default='0', help='device id to run')
    parser.add_argument('--crop_size', type=int, default=176, help='crop size for images')
    parser.add_argument('--map_size', type=int, default=44, help='size for attention maps')
    parser.add_argument('--au_num', type=int, default=12, help='number of AUs')
    parser.add_argument('--land_num', type=int, default=49, help='number of landmarks')
    parser.add_argument('--eval_batch_size', type=int, default=4, help='mini-batch size for evaluation')
    parser.add_argument('--start_epoch', type=int, default=0, help='starting epoch')
    parser.add_argument('--n_epochs', type=int, default=12, help='number of total epochs')
    parser.add_argument('--num_workers', type=int, default=4)
    # parser.add_argument('--pred_AU', type=str2bool, default=True)
    # parser.add_argument('--vis_attention', type=str2bool, default=False)

    parser.add_argument('--region_learning', type=str, default='HMRegionLearning')
    parser.add_argument('--align_net', type=str, default='AlignNet')
    parser.add_argument('--local_attention_refine', type=str, default='LocalAttentionRefine')
    parser.add_argument('--local_au_net', type=str, default='LocalAUNetv2')
    parser.add_argument('--global_au_feat', type=str, default='HLFeatExtractor')
    parser.add_argument('--au_net', type=str, default='AUNet')
    parser.add_argument('--unit_dim', type=int, default=8, help='unit dims')
    parser.add_argument('--model_path', type=str, default='../weights/JAAv2')
    parser.add_argument('--prefix', type=str, default='')

    # Directories.
    parser.add_argument('--test_mode', action="store_true", default=False,
                    help='Test mode, AU and landmark detection on a single img and visualize result')
    parser.add_argument('--test_img', type=str, default='../JAANet/data/imgs/test.jpg')
    parser.add_argument('--dets_path', type=str, default='../Results/face_detection.h5',
                    help='path to face detection results')
    parser.add_argument('-outpath', '--output_path',  default="../Results/AU_and_land.csv",
                    help='path to the output csv/hdf5 file')
    parser.add_argument('--output_type', type=str, default='csv',
                    help='format of the output file, csv or h5')
    config = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = config.gpu_id
    parser.print_usage()

    ## set loss criterion
    use_gpu = torch.cuda.is_available()

    ## set network modules
    region_learning = network.network_dict[config.region_learning](input_dim=3, unit_dim=config.unit_dim)
    align_net = network.network_dict[config.align_net](crop_size=config.crop_size, map_size=config.map_size,
                                                           au_num=config.au_num, land_num=config.land_num,
                                                           input_dim=config.unit_dim * 8)
    local_attention_refine = network.network_dict[config.local_attention_refine](au_num=config.au_num,
                                                                                     unit_dim=config.unit_dim)
    local_au_net = network.network_dict[config.local_au_net](au_num=config.au_num, input_dim=config.unit_dim * 8,
                                                                 unit_dim=config.unit_dim)
    global_au_feat = network.network_dict[config.global_au_feat](input_dim=config.unit_dim * 8,
                                                                     unit_dim=config.unit_dim)
    au_net = network.network_dict[config.au_net](au_num=config.au_num, input_dim=12000, unit_dim=config.unit_dim)

    if use_gpu:
        region_learning = region_learning.cuda()
        align_net = align_net.cuda()
        local_attention_refine = local_attention_refine.cuda()
        local_au_net = local_au_net.cuda()
        global_au_feat = global_au_feat.cuda()
        au_net = au_net.cuda()
    
    # load weights
    region_learning.train(False)
    align_net.train(False)
    local_attention_refine.train(False)
    local_au_net.train(False)
    global_au_feat.train(False)
    au_net.train(False)
    region_learning.load_state_dict(torch.load(config.model_path + '/region_learning.pth'))
    align_net.load_state_dict(torch.load(config.model_path + '/align_net.pth'))
    local_attention_refine.load_state_dict(torch.load(config.model_path + '/local_attention_refine.pth'))
    local_au_net.load_state_dict(torch.load(config.model_path + '/local_au_net.pth'))
    global_au_feat.load_state_dict(torch.load(config.model_path + '/global_au_feat.pth'))
    au_net.load_state_dict(torch.load(config.model_path + '/au_net.pth'))

    # test_model, prepare img, predict AU
    if config.test_mode:
        with open(config.test_img, 'rb') as f:
            with Image.open(f) as img:
                img = img.convert('RGB')
        raw_img = np.array(prep.image_crop(config.crop_size)(img))
        test_transform = prep.image_test(config.crop_size)
        img = test_transform(img)
        if use_gpu:
            img = img.cuda()
        img = img[None, :, :, :]
        region_feat = region_learning(img)
        align_feat, align_output, aus_map = align_net(region_feat)
        if use_gpu:
            aus_map = aus_map.cuda()
        output_aus_map = local_attention_refine(aus_map.detach())
        local_au_out_feat, local_aus_output = local_au_net(region_feat, output_aus_map)
        local_aus_output = (local_aus_output[:, 1, :]).exp()
        global_au_out_feat = global_au_feat(region_feat)
        concat_au_feat = torch.cat((align_feat, global_au_out_feat, local_au_out_feat.detach()), 1)
        aus_output = au_net(concat_au_feat)
        aus_output = (aus_output[:,1,:]).exp()
        all_local_output = local_aus_output.data.cpu().float().numpy()
        all_output = aus_output.data.cpu().float().numpy()
        all_pred_land = align_output.data.cpu().float().numpy()
        print("AU order: 1 2 4 6 7 10 12 14 15 17 23 24")
        print(all_pred_land)
        print(all_output)
        print(all_local_output)
        # plot landmarks (find details of landmark indices in BP4D paper)
        plt.imshow(raw_img)
        for i in range(0, all_pred_land.shape[1], 2):
            plt.plot(int(all_pred_land[0, i]), int(all_pred_land[0, i+1]), '.', 'r')
        plt.show()

# load face dets
face_det_info_path = config.dets_path
# face_det_info = pd.read_hdf(face_det_info_path, 'df')
with pd.HDFStore(face_det_info_path) as store:
    face_det_info, metadata = h5load(store)
sample_rate = metadata['fs']
data_type = metadata['data_type']
data_path = metadata['data_path']

# load data
num_cores = len(os.sched_getaffinity(0))
if len(config.dets_path) == 0 or (not os.path.exists(config.dets_path)):
    raise ValueError('path' + config.dets_path + ' cannot be found')
ds = InfFaceDataset(dets=face_det_info, data_path=data_path,
                    data_type=data_type, fs=sample_rate, transform=AU_transform(), size=200)
if use_gpu:
    batch_size = 16
    loader = DataLoader(ds, batch_size=batch_size, num_workers=num_cores)
else:
    loader = DataLoader(ds, batch_size=1, num_workers=num_cores)
    

# detect AUs and landmarks
output_df = ds.face_loc
AUs = []  # AU order: 1 2 4 6 7 10 12 14 15 17 23 24
lands = [] # (find details of landmark indices in BP4D paper)
loop_start = time.time()
for batch_idx, inputs in enumerate(loader):
    cycle_start = time.time()
    if use_gpu:
        inputs = inputs.cuda()
    region_feat = region_learning(inputs)
    align_feat, align_output, aus_map = align_net(region_feat)
    if use_gpu:
        aus_map = aus_map.cuda()
    output_aus_map = local_attention_refine(aus_map.detach())
    local_au_out_feat, local_aus_output = local_au_net(region_feat, output_aus_map)
    local_aus_output = (local_aus_output[:, 1, :]).exp()
    global_au_out_feat = global_au_feat(region_feat)
    concat_au_feat = torch.cat((align_feat, global_au_out_feat, local_au_out_feat.detach()), 1)
    aus_output = au_net(concat_au_feat)
    aus_output = (aus_output[:,1,:]).exp()
    all_local_output = local_aus_output.data.cpu().float().numpy()
    all_output = aus_output.data.cpu().float().numpy()
    all_pred_land = align_output.data.cpu().float().numpy()
    # save results
    for output in all_output:
        AUs.append(output)
    for land in all_pred_land:
        lands.append(land)
    # print out time
    one_cycle = time.time() - cycle_start
    time_elapse = time.time() - loop_start
    print("Current batch: {0:d}/{1:d}\n".format(batch_idx, loader.__len__()))
    print("Time elapsed: {:.4f}s".format(time_elapse))
output_df['AUs'] = AUs
output_df['landmarks'] = lands
# save to file
if config.output_type=='h5':    
    h5store(config.output_path, output_df, **metadata)
else:
    output_df.to_csv(config.output_path)
