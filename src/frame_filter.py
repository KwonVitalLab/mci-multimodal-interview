'''
python frame_filter.py -data_path "/path/to/input_features.csv" -ranges_path "/path/to/speaker_frames.csv" -output_path "/path/to/participant_only_features.csv"
'''
import pandas as pd
import argparse
import ast


def filter_max_difference(group):
	#Calculate the difference and find the index of the maximum value
	return group.loc[(group['loc'].apply(lambda x: x[3] - x[1])).idxmax()]

def filter_frames(frames_csv, ranges_csv, output_csv):
	#Load the CSV files
	data = pd.read_csv(frames_csv)
	ranges_df = pd.read_csv(ranges_csv)
	if 'Unnamed: 0' in data.columns:
		data = data.drop('Unnamed: 0', axis=1)
	#Prepare an empty DataFrame to hold the filtered results
	filtered_frames = pd.DataFrame()
	#Check each range in the ranges CSV and filter the frames CSV accordingly
	for index, row in ranges_df.iterrows():
		start_frame = row['start_frame']
		end_frame = row['end_frame']
		condition = (data['frame'] >= start_frame) & (data['frame'] <= end_frame)
		filtered_frames = pd.concat([filtered_frames, data[condition]])
	#Drop duplicates if a frame falls into multiple ranges
	filtered_frames.drop_duplicates(inplace=True)
	filtered_frames['loc'] = filtered_frames['loc'].apply(ast.literal_eval)
	
	result = filtered_frames.groupby('frame').apply(filter_max_difference).reset_index(drop=True)
	#Save the filtered DataFrame to a new CSV file
	result.to_csv(output_csv, index=False)
	print(f"Filtered data saved to '{output_csv}'.")
def main():
	#Set up argument parser
	parser = argparse.ArgumentParser(description="Filter frames CSV based on ranges specified in another CSV.")
	parser.add_argument('-data_path', type=str, help="The CSV file with frame data.")
	parser.add_argument('-ranges_path', type=str, help="The CSV file with start and end frame ranges.")
	parser.add_argument('-output_path', type=str, help="The output CSV file name for the filtered data.")
	#Parse arguments
	args = parser.parse_args()
	#Run the filter function
	filter_frames(args.data_path, args.ranges_path, args.output_path)

if __name__ == "__main__":
	main()
