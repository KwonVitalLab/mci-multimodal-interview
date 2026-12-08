# python rppg_window_filter.py -data_path /path/to/rppg/unfiltered/SUBJECT_ID/rppg_medians.npy -ranges_path /path/to/switch_frames/SUBJECT_ID/SUBJECT_ID_w1d1_speaker_frames.csv -output_path /path/to/rppg/participant_only/SUBJECT_ID/rppg_medians.npy
import numpy as np
import pandas as pd
import argparse

# Set up argument parser
parser = argparse.ArgumentParser(description="Filter rppg signals based on ranges specified in time frame csv file.")
parser.add_argument('-data_path', type=str, help="The npy file with rppg data.")
parser.add_argument('-ranges_path', type=str, help="The CSV file with start and end frame ranges.")
parser.add_argument('-output_path', type=str, help="The output npy file name for the filtered data.")
# Parse arguments
args = parser.parse_args()

# Load rPPG signals and intervals
rppg_data = np.load(args.data_path, allow_pickle=True).item()
patient_time_intervals = pd.read_csv(args.ranges_path)

bvps = rppg_data['bvps']
timesES = rppg_data['timesES']
bpmES = rppg_data['bpmES']

def filter_rppg (bvps, timesES, bpmES, time_intervals, window_size=6):
	filtered_bvps = []
	filtered_timesES = []
	filtered_bpmES = []
	for index, row in time_intervals.iterrows():
		start_time = row['start_frame']
		end_time = row['end_frame']
		if end_time - start_time < window_size:
			continue
		for i in range(len(timesES)):
			middle_time = timesES[i]
			if middle_time + window_size / 2 > end_time:
				break
			window_start = middle_time - window_size / 2
			window_end = middle_time + window_size / 2
			if window_start >= start_time and window_end <= end_time:
				filtered_bvps.append(bvps[i])
				filtered_timesES.append(timesES[i])
				filtered_bpmES.append(bpmES[i])
	return np.array(filtered_bvps), np.array(filtered_timesES), np.array(filtered_bpmES)

# apply filter
filtered_bvps, filtered_timesES, filtered_bpmES = filter_rppg(bvps, timesES, bpmES, patient_time_intervals)

# Save
filtered_results = {'bvps': filtered_bvps, 'timesES': filtered_timesES, 'bpmES': filtered_bpmES}
np.save(args.output_path, filtered_results)
print('Filtered rppg signals saved to', args.output_path)
