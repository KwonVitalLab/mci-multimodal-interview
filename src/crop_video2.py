'''
Add mask to mask out smaller face at the bottom of the video screen
example:
python crop_video2.py --video_path "/path/to/input_video.mp4" --output_path "/path/to/masked.avi"
ffmpeg -i masked.avi -c:v libx264 -pix_fmt yuv420p -movflags +faststart -profile:v high -level 4.0 -preset slow -crf 23 masked.mp4
'''
import cv2
import argparse

parser = argparse.ArgumentParser(description='Process a video file to add a black rectangle.')
parser.add_argument('--video_path', default="./test.mp4", help='Path to the video.')
parser.add_argument('--output_path', default="./temp_result.avi", help='Path to the temporary output AVI file (for processing).')
args = parser.parse_args()

cap = cv2.VideoCapture(args.video_path)
if not cap.isOpened():
    print("Error opening video file")
    exit(1)

# Use an AVI container with an uncompressed codec for intermediate processing
fourcc = cv2.VideoWriter_fourcc(*'MJPG')
out = cv2.VideoWriter(args.output_path, fourcc, cap.get(cv2.CAP_PROP_FPS), (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
w = frame_width // 9
h = frame_height // 6
x = (frame_width - w) // 2
y = frame_height - h

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 0), -1)
    out.write(frame)

cap.release()
out.release()
