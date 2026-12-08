# with pyVHR kernel

from pyVHR.analysis.pipeline import Pipeline
from pyVHR.plot.visualize import *
from pyVHR.utils.errors import getErrors, printErrors, displayErrors
import numpy as np
import argparse

parser = argparse.ArgumentParser(description='rPPG extraction')
parser.add_argument('-path', '--video_path',  default="./test.mp4", help='path to the video')
parser.add_argument('-outpath', '--output_path',  default="./rppg_medians.npy", help='path to the output csv/hdf5 file')
parser.add_argument('--batch_size', type=int, default=32, help='processing batch size')
parser.add_argument('--patch', action='store_true')
args = parser.parse_args()
parser.print_usage()


# params
wsize = 6                  # window size in seconds

"""
“patches” means: instead of extracting one rPPG signal from one big face ROI, pyVHR splits the face/skin region into many small square regions (“patches”) and extracts an rPPG signal from each patch, then combines them
"""
if args.patch:
    roi_approach = 'patches'
    method = 'cpu_OMIT'       # one of the methods implemented in pyVHR
else:
    roi_approach = 'holistic'   # 'holistic' or 'patches'
    method = 'cupy_POS'       # one of the methods implemented in pyVHR
bpm_est = 'median'     # BPM final estimate, if patches choose 'median' or 'clustering', clustering may result in errors in bpmES


# run
pipe = Pipeline()          # object to execute the pipeline
bvps, timesES, bpmES = pipe.run_on_video(args.video_path,
                                        winsize=wsize, 
                                        roi_method='convexhull',
                                        roi_approach=roi_approach,
                                        method=method,
                                        estimate=bpm_est,
                                        # patch_size=0, 
                                        RGB_LOW_HIGH_TH=(5,230),
                                        Skin_LOW_HIGH_TH=(5,230),
                                        pre_filt=True,
                                        post_filt=True,
                                        cuda=True, 
                                        verb=True)

"""
bvps

This is the BVP (blood volume pulse) waveform estimated from the video.

It’s a time series: one value per time point (often per frame or per small step).

This is your core temporal rPPG signal.

timesES

Array of time stamps (in seconds) corresponding to the estimated heart-rate values in bpmES (and/or to the BVP signal, depending on pyVHR internals).

Also a time axis → directly encodes temporal info.

bpmES

A series of heart rate estimates (in BPM) over time, typically computed over sliding windows of length winsize = 6 seconds.
"""


print(timesES,bpmES)
results = {
    'bvps': bvps,
    'timesES': timesES,
    'bpmES': bpmES,
}
np.save(args.output_path, results)
# ERRORS
'''
fps=25
RMSE, MAE, MAX, PCC, CCC, SNR = getErrors(bvps, fps, bpmES, bpmGT, timesES, timesGT)
printErrors(RMSE, MAE, MAX, PCC, CCC, SNR)
displayErrors(bpmES, bpmGT, timesES, timesGT)
'''
