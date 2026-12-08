from PIL import Image
import numpy as np
import h5py
import torch.utils.data as data
import pandas as pd
import os
import cv2
from skimage.transform import resize
from tqdm import tqdm
from torchvision import transforms
import warnings


def video2hdf5(data_path, output_path, fs=1):
    """
    create a hdf5 file that stores video frames for faster io
    Args:
        data_path: path to a video
        output_path: output path to the created hdf5 file
        fs: sampling frequency of the video, defaulted to 1
    """
    cap = cv2.VideoCapture(data_path)
    if cap.isOpened() is False:
        raise IOError(
            "non-existing or corrupted video file" + data_path + ", please check again"
        )
    try:
        gap = int(cap.get(cv2.CAP_PROP_FPS) / fs)
    except:
        gap = 1
        print("Unable to obtain FPS info for this video, processing every frame ...")
    video_len = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ds_len = int(video_len / gap)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    with h5py.File(output_path, "w") as f:
        dset = f.create_dataset(
            os.path.splitext(os.path.basename(data_path))[0],
            (ds_len, height, width, 3),
            dtype="uint8",
        )
        for i in tqdm(range(ds_len)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i * gap)
            dret, dframe = cap.read()
            if dret is False:
                dframe = np.zeros([height, width, 3])
                dframe[:, :, :] = np.nan
            # # BGR2RGB
            # dframe = np.array(
            #     [dframe[:, :, 2], dframe[:, :, 1], dframe[:, :, 0]])
            # dframe = dframe.swapaxes(0, 1).swapaxes(1, 2)
            dset[i, :, :, :] = dframe
    cap.release()


class InfDataset(data.Dataset):
    """transform raw data to dataset for Pytorch inference
    Args:
        data_path: path to the folder of images (and nothing else), or to a video/hdf5 file
        data_type: 'image', 'video', or 'hdf5' (default)
        transform (callable, optional): A function/transform that  takes in an PIL image
        and returns a transformed version. E.g, ``transforms.RandomCrop``
        split (optional): split into 'train', 'test' or 'evl', use all the data when not set
        fs: sampling frequency of the video, defaulted to 1
    note:
        color channels stored as BGR; Hdf5 file only has one dataset.
    """

    def __init__(self, data_path, split=None, transform=None, data_type="hdf5", fs=1, pre_load_frames=True):
        self.transform = transform
        self.split = split
        self.data_type = data_type
        self.data_path = data_path
        self.fs = fs
        self.pre_load_frames = pre_load_frames
        self.video_frame_list = []
        if data_type == "hdf5":
            h5_file = h5py.File(data_path, "r")
            self.data = h5_file[list(h5_file.keys())[0]]
        elif data_type == "video":
            self.data = cv2.VideoCapture(data_path)
            if self.data.isOpened() is False:
                raise IOError(
                    "non-existing or corrupted video file"
                    + data_path
                    + ", please check again"
                )
            try:
                self.gap = int(self.data.get(cv2.CAP_PROP_FPS) / fs)
            except:
                self.gap = 1
                warnings.warn(
                    "Unable to obtain FPS info for this video, processing every frame ..."
                )
            # get resolution to set default img shape
            try:
                self.resolution = (
                    int(self.data.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    int(self.data.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    3,
                )
            except:
                self.resolution = None
                warnings.warn(
                    "Unable to set default resolution, could lead to Error if corrupted frame encountered"
                )
            # self.data.release()
            if pre_load_frames:
                print("Pre-loading video frames set as True, loading")
                cap = self.data
                success = cap.grab()
                for frame_cnt in tqdm(range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))):
                    if frame_cnt % self.gap == 0:
                        _, img = cap.retrieve()
                        self.video_frame_list.append(img)
                    success = cap.grab()
                # cap.release()
        elif data_type == "image":
            self.data = sorted(os.listdir(data_path))
        else:
            raise NameError("unsupported data type, please check again")

    def __getitem__(self, index):
        if self.data_type == "hdf5":
            img = self.data[index]
        elif self.data_type == "video":
            if self.pre_load_frames:
                img = self.video_frame_list[index]
            else:
                # self.data = cv2.VideoCapture(self.data_path)
                self.data.set(cv2.CAP_PROP_POS_FRAMES, index * self.gap)
                _, img = self.data.read()
                # self.data.release()
        elif self.data_type == "image":
            img = cv2.imread(os.path.join(self.data_path, self.data[index]))
        # if loaded img is invalid/corrupted, return black array
        if img is None:
            if self.resolution is not None:
                img = np.zeros(self.resolution, dtype=np.uint8)
            else:
                # could fail
                img = np.zeros(self.__getitem__(index=index - 1), dtype=np.uint8)
        if self.transform is not None and img is not None:
            img = Image.fromarray(img)
            img = self.transform(img)
        return img

    def __len__(self):
        if self.data_type == "video":
            # self.data = cv2.VideoCapture(self.data_path)
            total_len = int(self.data.get(cv2.CAP_PROP_FRAME_COUNT))
            # self.data.release()
            return int(total_len / self.gap)
        # elif self.data_type == 'hdf5':
        #     return len(self.data)
        else:
            return len(self.data)


class InfFaceDataset(data.Dataset):
    """transform raw data to dataset of detected faces for Pytorch inference
    Args:
        data_path: path to the folder of images (and nothing else), or to a video/hdf5 file
        data_type: 'image', 'video' (default), or 'hdf5'
        transform (callable, optional): A function/transform that  takes in an PIL image
        and returns a transformed version. E.g, ``transforms.RandomCrop``
        split (optional): split into 'train', 'test' or 'evl', use all the data when not set
        fs: sampling frequency of the video, defaulted to 1
        dets: h5 detection file generated by 'detect_face.py'
        size: width (height) of the squared crop of the face
    note:
        color channels stored as BGR; Hdf5 file only has one dataset.
    """

    def __init__(
        self,
        data_path,
        dets,
        split=None,
        transform=None,
        data_type="video",
        fs=1,
        size=128,
        pre_load_frames=True,
    ):
        self.transform = transform
        self.split = split
        self.data_type = data_type
        self.data_path = data_path
        self.fs = fs
        self.dets = dets
        self.size = size
        self.pre_load_frames = pre_load_frames
        self.video_frame_list = []
        face_loc_df = pd.DataFrame(columns=["loc", "frame", "id"])
        for i, frame in enumerate(dets["face_loc"]):
            if len(frame) == 0:
                continue
            for cnt, face in enumerate(frame):
                frame_df = pd.DataFrame({"loc":[face], "frame":[i], "id":[cnt]})
                face_loc_df = pd.concat(
                    [face_loc_df, frame_df], 
                    ignore_index=True,
                    axis=0, 
                    join='outer',
                )
        self.face_loc = face_loc_df
        if data_type == "hdf5":
            h5_file = h5py.File(data_path, "r")
            self.data = h5_file[list(h5_file.keys())[0]]
        elif data_type == "video":
            self.data = cv2.VideoCapture(data_path)
            if self.data.isOpened() is False:
                raise IOError(
                    "non-existing or corrupted video file"
                    + data_path
                    + ", please check again"
                )
            try:
                self.gap = int(self.data.get(cv2.CAP_PROP_FPS) / fs)
            except:
                self.gap = 1
                print(
                    "Unable to obtain FPS info for this video, processing every frame ..."
                )
            # get resolution to set default img shape
            try:
                self.resolution = (
                    int(self.data.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    int(self.data.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    3,
                )
            except:
                self.resolution = None
                warnings.warn(
                    "Unable to set default resolution, could lead to Error if corrupted frame encountered"
                )
            if pre_load_frames:
                print("Pre-loading video frames set as True, loading")
                cap = self.data
                success = cap.grab()
                for frame_cnt in tqdm(range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))):
                    if frame_cnt % self.gap == 0:
                        _, img = cap.retrieve()
                        self.video_frame_list.append(img)
                    success = cap.grab()
        elif data_type == "image":
            self.data = sorted(os.listdir(data_path))
        else:
            raise NameError("unsupported data type, please check again")

    def __getitem__(self, index):
        frame_id = self.face_loc.loc[index]["frame"]
        face_id = self.face_loc.loc[index]["id"]
        loc = self.face_loc.loc[index]["loc"]
        if self.data_type == "hdf5":
            img = self.data[index]
        elif self.data_type == "video":
            if self.pre_load_frames:
                # edge case: IndexError: list index out of range w/ multiple people
                # img = self.video_frame_list[index]
                # read frame_id instead 
                img = self.video_frame_list[frame_id]
            else:
                # self.data = cv2.VideoCapture(self.data_path)
                self.data.set(cv2.CAP_PROP_POS_FRAMES, index * self.gap)
                _, img = self.data.read()
                # self.data.release()
        elif self.data_type == "image":
            img = cv2.imread(os.path.join(self.data_path, self.data[index]))
        # if loaded img is invalid/corrupted, return black array
        if img is None:
            if self.resolution is not None:
                img = np.zeros(self.resolution, dtype=np.uint8)
            else:
                # could fail
                img = np.zeros(self.__getitem__(index=index - 1), dtype=np.uint8)
        # extract face
        face = extract_face(img, loc, frame_id, face_id, size=self.size)
        if self.transform is not None and face is not None:
            face = Image.fromarray(face)
            face = self.transform(face)
        return face

    def __len__(self):
        return len(self.face_loc)


def extract_face(dframe, loc, frame_id, face_id, size=128):
    b0, b1, b2, b3 = loc[0], loc[1], loc[2], loc[3]
    dframe = np.array([dframe[:, :, 2], dframe[:, :, 1], dframe[:, :, 0]])
    dframe = dframe.swapaxes(0, 1).swapaxes(1, 2)  # BGR to RGB
    if (b3 - b1) > (b2 - b0):
        nb2 = (b2 + b0) / 2 + (b3 - b1) / 2
        nb0 = (b2 + b0) / 2 - (b3 - b1) / 2
        nb1 = b1
        nb3 = b3
    else:
        nb3 = (b3 + b1) / 2 + (b2 - b0) / 2
        nb1 = (b3 + b1) / 2 - (b2 - b0) / 2
        nb2 = b2
        nb0 = b0
    if nb1 > 0 and nb0 > 0 and nb2 < dframe.shape[1] and nb3 < dframe.shape[0]:
        dface = dframe[int(nb1) : int(nb3), int(nb0) : int(nb2), :]
    else:
        print(
            "face bbox out of range of face #"
            + str(face_id)
            + " at frame "
            + str(frame_id)
        )
        print("b0-b3: " + str(b0) + " " + str(b1) + " " + str(b2) + "     " + str(b3))
        print(
            "frame resolution is " + str(dframe.shape[0]) + "*" + str(dframe.shape[1])
        )
        dface = dframe[
            int(np.clip(b1, 0, dframe.shape[0])) : int(np.clip(b3, 0, dframe.shape[0])),
            int(np.clip(b0, 0, dframe.shape[1])) : int(np.clip(b2, 0, dframe.shape[1])),
            :,
        ]
        # dface = dframe[int(b1):int(b3), int(b0): int(b2), :]
    try:
        img = resize(
            dface, (size, size), mode="reflect", preserve_range=True, anti_aliasing=True
        ).astype(np.uint8)
    except:
        print("unknown error at face #" + str(face_id) + " at frame " + str(frame_id))
        print("nb0-nb3: " + str(nb0) + " " + str(nb1) + " " + str(nb2) + " " + str(nb3))
    return img


def highestPowerof2(n):
    res = 0
    for i in range(n, 0, -1):
        # If i is a power of 2
        if (i & (i - 1)) == 0:
            res = i
            break
    return res


def h5store(filename, df, **kwargs):
    store = pd.HDFStore(filename)
    store.put("df", df)
    store.get_storer("df").attrs.metadata = kwargs
    store.close()


def h5load(store):
    data = store["df"]
    metadata = store.get_storer("df").attrs.metadata
    return data, metadata


def AU_transform(crop_size=176):
    normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    return transforms.Compose(
        [transforms.CenterCrop(crop_size), transforms.ToTensor(), normalize]
    )


# filter out invalid frames/images
def collate_fn_wo_none(batch):
    batch = list(filter(lambda x: x is not None, batch))
    return data.dataloader.default_collate(batch)
