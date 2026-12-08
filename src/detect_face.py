"""
detect face(s) and landmarks in the video/image, with batch processing acceleration

example: python detect_face.py -path ./VideowithEmotions.mp4 -t video 

python detect_face.py -path "/path/to/video.mp4" -t video -outpath "/path/to/output/face_detection.h5" --fs 1 --batch_size 4

"""

import os
import sys
import argparse
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
import numpy as np
import cv2
from joblib import Parallel, delayed
import pandas as pd

import time

pathname = os.path.dirname(sys.argv[0])
dir_name = os.path.abspath(pathname)
os.chdir(dir_name)
sys.path.insert(0, '../RetinaFace')
print(os.path.abspath(os.getcwd()))

from data import cfg_mnet, cfg_re50
from layers.functions.prior_box import PriorBox
from utils.nms.py_cpu_nms import py_cpu_nms
from models.retinaface import RetinaFace
from utils.box_utils import decode, decode_landm
from detect import check_keys, remove_prefix, load_model
from io_utils import *

parser = argparse.ArgumentParser(description='Face Detection via Retinaface')

parser.add_argument('-path', '--data_path',  default="../RetinaFace/curve/test.jpg",
                    help='path to the folder of images or to the video/hdf5 file')
parser.add_argument('-t', '--data_type', default='hdf5',
                    help="'image', 'video', or 'hdf5' (default)")
parser.add_argument('-outpath', '--output_path',  default="../Results/face_detection.h5",
                    help='path to the output hdf5 file')
parser.add_argument('--test_mode', action="store_true", default=False,
                    help='Test mode, face detection on a single img and visualize result')
parser.add_argument('-m', '--trained_model', default='../weights/Resnet50_Final.pth',
                    type=str, help='Trained state_dict file path to open')
parser.add_argument('--network', default='resnet50',
                    help='Backbone network mobile0.25 or resnet50')
parser.add_argument('--cpu', action="store_true",
                    default=False, help='Use cpu inference')
parser.add_argument('--confidence_threshold', default=0.02,
                    type=float, help='confidence_threshold')
parser.add_argument('--top_k', default=5000, type=int, help='top_k')
parser.add_argument('--fs', default=1, type=int, help='sampling frequency for video data, frame/s')
parser.add_argument('--nms_threshold', default=0.4,
                    type=float, help='nms_threshold')
parser.add_argument('--keep_top_k', default=750, type=int, help='keep_top_k')
parser.add_argument('--batch_size', default=8, type=int, help='set batch size for forwarding')
args = parser.parse_args()
parser.print_usage()

num_cores = len(os.sched_getaffinity(0))


def post_process(cfg, im_height, im_width, scale, device, loc, conf, landms, args, priors=None):
    if priors is None:
        priorbox = PriorBox(cfg, image_size=(im_height, im_width))
        priors = priorbox.vectorized_forward()
        priors = priors.to(device)
    prior_data = priors.data
    boxes = decode(loc.data.squeeze(0), prior_data, cfg['variance'])
    boxes = boxes * scale / resize
    boxes = boxes.cpu().numpy()
    scores = conf.squeeze(0).data.cpu().numpy()[:, 1]
    landms = decode_landm(landms.data.squeeze(0), prior_data, cfg['variance'])
    scale1 = torch.Tensor([im_width, im_height, im_width, im_height,
                           im_width, im_height, im_width, im_height,
                           im_width, im_height])
    scale1 = scale1.to(device)
    landms = landms * scale1 / resize
    landms = landms.cpu().numpy()

    # # ------------  parallelize on cpus  --------------------------
    # priorbox = PriorBox(cfg, image_size=(im_height, im_width))
    # priors = priorbox.forward()
    # prior_data = priors.data
    # boxes = decode(loc.data.squeeze(0), prior_data, cfg['variance'])
    # boxes = boxes * scale / resize
    # boxes = boxes.numpy()
    # scores = conf.squeeze(0).data.numpy()[:, 1]
    # landms = decode_landm(landms.data.squeeze(0), prior_data, cfg['variance'])
    # scale1 = torch.Tensor([im_width, im_height, im_width, im_height,
    #                        im_width, im_height, im_width, im_height,
    #                        im_width, im_height])
    # scale1 = scale1
    # landms = landms * scale1 / resize
    # landms = landms.numpy()
    # -----------------------------------------------------------------

    # ignore low scores
    inds = np.where(scores > args.confidence_threshold)[0]
    boxes = boxes[inds]
    landms = landms[inds]
    scores = scores[inds]

    # keep top-K before NMS
    order = scores.argsort()[::-1][:args.top_k]
    boxes = boxes[order]
    landms = landms[order]
    scores = scores[order]

    # do NMS
    dets = np.hstack((boxes, scores[:, np.newaxis])).astype(
        np.float32, copy=False)
    keep = py_cpu_nms(dets, args.nms_threshold)
    # keep = nms(dets, args.nms_threshold,force_cpu=args.cpu)
    dets = dets[keep, :]
    landms = landms[keep]

    # keep top-K faster NMS
    dets = dets[:args.keep_top_k, :]
    landms = landms[:args.keep_top_k, :]

    dets = np.concatenate((dets, landms), axis=1)

    del loc, conf, landms

    return dets


if __name__ == '__main__':
    torch.set_grad_enabled(False)
    cfg = None
    if args.network == "mobile0.25":
        cfg = cfg_mnet
    elif args.network == "resnet50":
        cfg = cfg_re50
    # net and model
    net = RetinaFace(cfg=cfg, phase='test')
    net = load_model(net, args.trained_model, args.cpu)
    net.eval()
    print('Finished loading model!')
    # print(net)
    cudnn.benchmark = True
    device = torch.device("cpu" if args.cpu else "cuda")
    net = net.to(device)

    resize = 1

    # inference on single image and visualize
    if args.test_mode:
        # for img testing
        image_path = args.data_path
        img_raw = cv2.imread(image_path, cv2.IMREAD_COLOR)

        # # for video testing
        # cap = cv2.VideoCapture(args.data_path)
        # cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        # _, img_raw = cap.read()

        img = np.float32(img_raw)
        im_height, im_width, _ = img.shape
        scale = torch.Tensor([im_width, im_height, im_width, im_height])
        img -= (104, 117, 123)
        img = img.transpose(2, 0, 1)  # channel first
        img = torch.from_numpy(img).unsqueeze(0)
        img = img.to(device)
        scale = scale.to(device)
        tic = time.time()
        loc, conf, landms = net(img)  # forward pass
        # print('net forward time: {:.4f}'.format(time.time() - tic))
        tic = time.time()
        dets = post_process(cfg, im_height, im_width, scale,
                            device, loc, conf, landms, args)
        
        print(dets)
        # print('Postprocess time: {:.4f}'.format(time.time() - tic))
        # plot image
        for b in dets:
            if b[4] < 0.9:
                continue
            text = "{:.4f}".format(b[4])
            b = list(map(int, b))
            # CV2 bounding box
            # x1, y1 - -----
            # |             |
            # |             |
            # |             |
            # --------x2, y2
            cv2.rectangle(img_raw, (b[0], b[1]), (b[2], b[3]), (0, 0, 255), 2)
            cx = b[0]
            cy = b[1] + 12
            cv2.putText(img_raw, text, (cx, cy),
                        cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255))
            # landms
            cv2.circle(img_raw, (b[5], b[6]), 1, (0, 0, 255), 4)
            cv2.circle(img_raw, (b[7], b[8]), 1, (0, 255, 255), 4)
            cv2.circle(img_raw, (b[9], b[10]), 1, (255, 0, 255), 4)
            cv2.circle(img_raw, (b[11], b[12]), 1, (0, 255, 0), 4)
            cv2.circle(img_raw, (b[13], b[14]), 1, (255, 0, 0), 4)
        # save image
        name = "result.jpg"
        cv2.imwrite(name, img_raw)
        exit()

    # load data
    if len(args.data_path) == 0 or (not os.path.exists(args.data_path)):
        raise ValueError('path' + args.data_path + ' cannot be found')
    ds = InfDataset(data_path=args.data_path, data_type=args.data_type,fs=args.fs)
    if args.cpu:
        loader = DataLoader(ds, batch_size=1, num_workers=num_cores)
    else:
        # gpu_mem = torch.cuda.get_device_properties(device).total_memory
        # avail_gpu_mem = gpu_mem - torch.cuda.memory_allocated(device)
        # max_batchsize = int(highestPowerof2(
        #     int(np.floor(avail_gpu_mem/sys.getsizeof(ds[0][0])))))
        # batch_size = int(max_batchsize/4)
        batch_size = args.batch_size
        # print(max_batchsize)
        if args.data_type=='video':
            loader = DataLoader(ds, batch_size=8, num_workers=8)
        else:
            loader = DataLoader(ds, batch_size=batch_size, num_workers=num_cores)
    print(f"Video {args.data_path} found and dataset loaded")
    print(f"processing {len(ds)} frames, dataloder: {len(loader)}, frame 0 sum: {np.sum(ds[0])}\n")
    if len(ds)>100:
        tic = time.time()
        for i in range(100):
            img = ds[i] # manual load
        print(time.time()-tic)
    
    results = []
    df = pd.DataFrame(columns=['face_prob', 'face_loc', 'landms'])
    loop_start = time.time()
    for batch_idx, inputs in enumerate(loader):
        cycle_start = time.time()
        bs, h, w, c = np.shape(inputs)
        inputs = inputs.type(torch.float32)
        inputs -= torch.tensor([104, 117, 123])
        scale = torch.Tensor([w, h, w, h])
        inputs = inputs.permute(0, 3, 1, 2)
        inputs = inputs.to(device)
        scale = scale.to(device)
        tic = time.time()
        print('pre forward time: {:.3f}'.format(tic-cycle_start))
        loc, conf, landms = net(inputs)  # forward pass
        print('net forward time: {:.3f}'.format(time.time() - tic))
        tic = time.time()
        del inputs
        if batch_idx==0:
            priorbox = PriorBox(cfg, image_size=(h, w))
            priors = priorbox.vectorized_forward()
            priors = priors.to(device)
        # move outs to cpu first for better parallel performance and save GPU ram ----
        # loc, conf, landms = loc.cpu(), conf.cpu(), landms.cpu()
        # scale = scale.to(torch.device("cpu"))
        # ----------------------------------------------------------------------------
        # dets_list = Parallel(n_jobs=8)(delayed(post_process)(cfg, h, w, scale,
        #             device, loc[i:i+1], conf[i:i+1], landms[i:i+1], args, priors=priors) for i in range(bs))
        dets_list = []
        for i in range(bs):
            dets = post_process(
                cfg, h, w, scale, device, loc[i:i+1], conf[i:i+1], landms[i:i+1], args, priors=priors)
            dets_list.append(dets)
        print('Postprocessing time: {:.4f}'.format(time.time() - tic))
        # save results
        for dets in dets_list:
            probs = []
            locs = []
            landms = []
            for b in dets:
                if b[4]>0.9:
                    probs.append(b[4])
                    b = list(map(int, b))
                    locs.append(b[:4])
                    landms.append(b[5:])
            df = df.append({'face_prob': probs, 'face_loc': locs, 'landms': landms}, ignore_index=True)
        one_cycle = time.time() - cycle_start
        time_elapse = time.time() - loop_start
        print("Current batch: {0:d}/{1:d}".format(batch_idx, loader.__len__()))
        print("One batch: {:.3f}s, Time elapsed: {:.3f}s\n".format(one_cycle, time_elapse), flush=True)
    # save to hdf5
    # store = df.to_hdf(args.output_path, key='df', mode='w')
    # load pd.read_hdf('face_detection.h5', 'df')
    # add metadata
    attrs = {}
    attrs['fs'] = args.fs
    attrs['data_type'] = args.data_type
    attrs['data_path'] = args.data_path
    h5store(args.output_path, df, **attrs)
