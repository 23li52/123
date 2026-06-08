import os
from PIL import Image
import numpy as np
import torch
from torchvision.io import read_video, write_jpeg
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

__all__ = ('MVTecDataset', )

MVTEC_CLASS_NAMES = ['bottle', 'cable', 'capsule', 'carpet', 'grid',
               'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
               'tile', 'toothbrush', 'transistor', 'wood', 'zipper']

class MVTecDataset(Dataset):
    def __init__(self, c, is_train=True):
        assert c.class_name in MVTEC_CLASS_NAMES, 'class_name: {}, should be in {}'.format(c.class_name, MVTEC_CLASS_NAMES)
        self.dataset_path = c.data_path
        self.class_name = c.class_name
        self.is_train = is_train
        self.input_size = c.input_size
        # load dataset
        self.x, self.y, self.mask = self.load_dataset_folder()
        # set transforms
        if is_train:
            self.transform_x = T.Compose([
                T.Resize(c.input_size, InterpolationMode.LANCZOS),
                T.ToTensor()])
        # test:
        else:
            self.transform_x = T.Compose([
                T.Resize(c.input_size, InterpolationMode.LANCZOS),
                T.ToTensor()])
        # mask
        self.transform_mask = T.Compose([
            T.Resize(c.input_size, InterpolationMode.NEAREST),
            T.ToTensor()])

        self.normalize = T.Compose([T.Normalize(c.img_mean, c.img_std)])

    def __getitem__(self, idx):
        x, y, mask = self.x[idx], self.y[idx], self.mask[idx]
        #x = Image.open(x).convert('RGB')
        x = Image.open(x)
        if self.class_name in ['zipper', 'screw', 'grid']:  # handle greyscale classes
            x = np.expand_dims(np.array(x), axis=2)
            x = np.concatenate([x, x, x], axis=2)
            
            x = Image.fromarray(x.astype('uint8')).convert('RGB')
        #
        x = self.normalize(self.transform_x(x))
        #
        if y == 0:
            mask = torch.zeros([1, *self.input_size])
        else:
            mask = Image.open(mask)
            mask = self.transform_mask(mask)

        return x, y, mask

    def __len__(self):
        return len(self.x)

    def load_dataset_folder(self):
        phase = 'train' if self.is_train else 'test'
        x, y, mask = [], [], []

        img_dir = os.path.join(self.dataset_path, self.class_name, phase)
        gt_dir = os.path.join(self.dataset_path, self.class_name, 'ground_truth')

        img_types = sorted(os.listdir(img_dir))
        for img_type in img_types:

            # load images
            img_type_dir = os.path.join(img_dir, img_type)
            if not os.path.isdir(img_type_dir):
                continue
            img_fpath_list = sorted([os.path.join(img_type_dir, f)
                                     for f in os.listdir(img_type_dir)])
            x.extend(img_fpath_list)

            # load gt labels
            if img_type == 'good':
                y.extend([0] * len(img_fpath_list))
                mask.extend([None] * len(img_fpath_list))
            else:
                y.extend([1] * len(img_fpath_list))
                gt_type_dir = os.path.join(gt_dir, img_type)
                img_fname_list = [os.path.splitext(os.path.basename(f))[0] for f in img_fpath_list]
                gt_fpath_list = [os.path.join(gt_type_dir, img_fname + '_mask.png')
                                 for img_fname in img_fname_list]
                mask.extend(gt_fpath_list)

        assert len(x) == len(y), 'number of x and y should be same'

        return list(x), list(y), list(mask)

VISA_CLASS_NAMES = ['candle', 'capsules', 'cashew', 'chewinggum', 
                    'fryum', 'macaroni1', 'macaroni2', 
                    'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']

class VisADataset(Dataset):
    """VisA数据集加载器
    数据集结构:
    - dataset_path/
      - class_name/
        - Data/
          - Images/
            - Normal/  (正常图像)
            - Anomaly/ (异常图像)
          - Masks/
            - Anomaly/ (异常掩码)
    """
    def __init__(self, c, is_train=True):
        assert c.class_name in VISA_CLASS_NAMES, 'class_name: {}, should be in {}'.format(c.class_name, VISA_CLASS_NAMES)
        self.dataset_path = c.data_path
        self.class_name = c.class_name
        self.is_train = is_train
        self.input_size = c.input_size
        # load dataset
        self.x, self.y, self.mask = self.load_dataset_folder()
        # set transforms
        self.transform_x = T.Compose([
            T.Resize(c.input_size, InterpolationMode.LANCZOS),
            T.ToTensor()])
        # mask
        self.transform_mask = T.Compose([
            T.Resize(c.input_size, InterpolationMode.NEAREST),
            T.ToTensor()])

        self.normalize = T.Compose([T.Normalize(c.img_mean, c.img_std)])

    def __getitem__(self, idx):
        x, y, mask = self.x[idx], self.y[idx], self.mask[idx]
        x = Image.open(x).convert('RGB')
        x = self.normalize(self.transform_x(x))
        if y == 0:
            mask = torch.zeros([1, *self.input_size])
        else:
            mask = Image.open(mask)
            mask = self.transform_mask(mask)

        return x, y, mask

    def __len__(self):
        return len(self.x)

    def load_dataset_folder(self):
        """加载VisA数据集文件夹
        VisA数据集结构:
        - class_name/Data/Images/Normal/  -> 正常图像
        - class_name/Data/Images/Anomaly/ -> 异常图像
        - class_name/Data/Masks/Anomaly/  -> 异常掩码
        
        训练集: 正常图像的80%
        测试集: 正常图像的20% + 所有异常图像
        """
        x, y, mask = [], [], []
        
        # 路径
        class_dir = os.path.join(self.dataset_path, self.class_name, 'Data')
        normal_dir = os.path.join(class_dir, 'Images', 'Normal')
        anomaly_dir = os.path.join(class_dir, 'Images', 'Anomaly')
        mask_dir = os.path.join(class_dir, 'Masks', 'Anomaly')
        
        # 加载正常图像
        if os.path.exists(normal_dir):
            normal_imgs = sorted([os.path.join(normal_dir, f) 
                                  for f in os.listdir(normal_dir) 
                                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            
            # 80%训练, 20%测试
            n_train = int(len(normal_imgs) * 0.8)
            
            if self.is_train:
                normal_imgs = normal_imgs[:n_train]
            else:
                normal_imgs = normal_imgs[n_train:]
            
            x.extend(normal_imgs)
            y.extend([0] * len(normal_imgs))
            mask.extend([None] * len(normal_imgs))
        
        # 测试时加载异常图像
        if not self.is_train and os.path.exists(anomaly_dir):
            anomaly_imgs = sorted([os.path.join(anomaly_dir, f) 
                                   for f in os.listdir(anomaly_dir) 
                                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            
            x.extend(anomaly_imgs)
            y.extend([1] * len(anomaly_imgs))
            
            # 加载对应的掩码
            for img_path in anomaly_imgs:
                img_name = os.path.splitext(os.path.basename(img_path))[0]
                mask_path = os.path.join(mask_dir, img_name + '.png')
                if os.path.exists(mask_path):
                    mask.append(mask_path)
                else:
                    mask.append(None)
        
        assert len(x) == len(y), 'number of x and y should be same'
        assert len(x) > 0, f'No images found in {class_dir}'

        return list(x), list(y), list(mask)