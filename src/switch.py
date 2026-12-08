import cv2
import easyocr
import os
# from multiprocessing import Pool
import re
import pandas as pd


# USER CONFIGURATION
FULL_DF_PATH = "/path/to/full_df.csv"
OUTPUT_PATH = "/path/to/switch_frames"


reader = easyocr.Reader (['en'], gpu=True)

def read_text(image):
    results = reader.readtext(image)
    confidence_threshold = 0.2
    for (bbox, text, prob) in results:
        if prob >= confidence_threshold:
            return (bbox, text, prob)
        return (bbox, text, prob)

def process_frame(frame):
    # frame = cv2.imread(frame_path)
    '''h, w = frame.shape[:2]
    vertical_start, vertical_end = int(h * 0.1), int(h * 0.3)
    horizontal_start, horizontal_end = int(w * 0.35), int(w * 0.65)
    frame_cropped = frame[vertical_start:vertical_end, horizontal_start:horizontal_end]'''
    # cv2.imwrite(output_file_name,frame_cropped) #to check
    
    text_data = read_text(frame)
    if text_data:
        _, text, _ = text_data
        return text
    else:
        print('No detectable text with sufficient confidence.')
        return None


def identify_speaker(text):
    if text is None:
        return "no speaker"
    if re.match(r"C\w{4}", text):
        return "participant"
    elif re.match(r"\b[A-Za-z]+ [A-Za-z]+\b", text):
        return "moderator"
    else:
        return "no speaker"


def get_frames(video_path,ppt,day,output_path):
    '''if not os.path.exists(output_path+'/'+ppt):
        os.makedirs(os.path.join(output_path,ppt))
    if not os.path.exists(output_path+'/'+ppt+'/'+day):
        os.makedirs(os.path.join(output_path,ppt,day))'''
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) 
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) 
    duration = total_frames / fps
    
    print("Video successfully opened.")
    
    speakers_dict = {}
    last_speaker = None
    
    for current_msec in range(0, int(duration * 1000),1000):
        cap.set(cv2.CAP_PROP_POS_MSEC, current_msec)
        ret, frame = cap.read()
        if not ret:
            print(f"End of video or read error at {current_msec/1000}s.")
            break
        
        text = process_frame(frame)
        speaker = identify_speaker(text)
        print(current_msec/1000,':')
        print(text)
        
        if speaker == 'participant':
            #cv2.imwrite(f'{output_path}/{ppt}/{day}/{day}_{current_msec/1000}.jpg',frame) # writeout the jpg
            if speaker not in speakers_dict:
                speakers_dict[speaker] = [(current_msec / 1000, (current_msec + 1000) / 1000)]
            else:
                if last_speaker == speaker:
                    speakers_dict[speaker][-1] = (speakers_dict[speaker][-1][0], (current_msec + 1000) / 1000)
                else:
                    speakers_dict[speaker].append((current_msec / 1000, (current_msec + 1000) / 1000))
        last_speaker = speaker
    cap.release()

    #adding
    subject_dir = os.path.join(output_path, ppt)#create a directory for each patient
    if not os.path.exists(subject_dir):
        os.makedirs(subject_dir)
    if 'participant' in speakers_dict:
        df = pd.DataFrame(speakers_dict['participant'], columns=['start_frame', 'end_frame'])
        csv_file_path = os.path.join(subject_dir, f"{ppt}_{day}_speaker_frames.csv")
        df.to_csv(csv_file_path, index=True)
    #end adding

    return speakers_dict


def extract_all(bool):
    if bool:
        output_path = OUTPUT_PATH
        paths_df = pd.read_csv(FULL_DF_PATH)
        video_paths_df = pd.concat([paths_df.loc[:, 'subject_id'], paths_df.loc[:, 'video_VC_week1_day1':'video_VC_week48_day2']], axis=1)
        # print(video_paths_df)

        for index, row in video_paths_df.iterrows():
            subject_id = row['subject_id']
            for col in video_paths_df.columns[1:]:  # Skip the first column (subject_id)
                week_match = re.search(r"week(\d+)", col)
                day_match = re.search(r"day(\d+)", col)
                week, day = int(week_match.group(1)) if week_match else None, int(day_match.group(1)) if day_match else None   
                video_path = row[col]
                day_info = f"w{week}d{day}"
                if pd.isnull(video_path) or video_path == '':
                    continue
                get_frames(video_path,subject_id,day_info,output_path)
    else:
        return

if __name__ == "__main__":
    extract_all(True)
