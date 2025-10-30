import os
import numpy as np
import scipy
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold,KFold
import warnings

warnings.filterwarnings('ignore')



class cam_can(Dataset):
    def __init__(self,cfg,flag):
        super().__init__()
        data=scipy.io.loadmat(os.path.join(cfg.root_path,cfg.data_path))
        self.features=data['timeSeries']
        self.labels=data[cfg.label_key]
        valid_indices=(self.labels!=-1).squeeze()
        self.features=self.features[valid_indices]
        self.labels=self.labels[valid_indices]
        
        if cfg.task_name=='classification':
            self.features, self.labels= self.get_k_fold_class(cfg.fold_i, self.features, self.labels,flag)
        else:
            self.features, self.labels= self.get_k_fold_regression(cfg.fold_i, self.features, self.labels,flag)
        self.features=torch.tensor(self.features,dtype=torch.float32)
        self.labels=torch.tensor(self.labels,dtype=torch.float32).reshape(-1)

    def __getitem__(self, index):
        return self.features[index],self.labels[index]
    
    def __len__(self):
        return len(self.labels)
    #scaling for regression and classification tasks
    def apply_scaling(self,x, scaler):
        original_features = x  # (B, C, L)

        # 调整数据形状，将时间维度展平为 (B * L, C)
        B, C, L = original_features.shape
        reshaped_features = original_features.transpose(0, 2, 1).reshape(-1, C)  # (B * L, C)

        # 对数据进行标准化
        scaled_features = scaler.transform(reshaped_features)  # (B * L, C)

        # 恢复原始形状 (B, C, L)
        scaled_features = scaled_features.reshape(B, L, C).transpose(0, 2, 1)  # (B, C, L)

        # 创建新的 Dataset
        return scaled_features
    def get_k_fold_class(self,fold_i,x,y,flag,seed=42):
        assert flag in['TRAIN','VALI','TEST']
        skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
        train_val_idx,test_idx=list(skf.split(np.zeros(len(y)),y))[fold_i]
        x_train_val=x[train_val_idx]
        y_train_val=y[train_val_idx]

        skf_inner=StratifiedKFold(n_splits=8,shuffle=True,random_state=seed)
        train_idx,val_idx=list(skf_inner.split(np.zeros(len(y_train_val)),y_train_val))[0]
        x_train=x_train_val[train_idx]
        y_train=y_train_val[train_idx]
        x_val=x_train_val[val_idx]
        y_val=y_train_val[val_idx]
        x_test=x[test_idx]
        y_test=y[test_idx]
        scaler=StandardScaler()
        train_features=x_train
        B,C,L=train_features.shape
        reshaped_train_features=train_features.transpose(0,2,1).reshape(-1,C)

        scaler.fit(reshaped_train_features)
        x_train = self.apply_scaling(x_train, scaler)
        x_val = self.apply_scaling(x_val, scaler)
        x_test = self.apply_scaling(x_test, scaler)
        if flag=='TRAIN':
            return x_train,y_train
        elif flag=='VALI':
            return x_val,y_val
        elif flag=='TEST':
            return x_test,y_test
    def get_k_fold_regression(self,fold_i,x,y,flag,seed=42):
        assert flag in['TRAIN','VALI','TEST']
        skf=KFold(n_splits=5,shuffle=True,random_state=seed)
        train_val_idx,test_idx=list(skf.split(y))[fold_i]
        x_train_val=x[train_val_idx]
        y_train_val=y[train_val_idx]

        skf_inner=KFold(n_splits=8,shuffle=True,random_state=seed)
        train_idx,val_idx=list(skf_inner.split(y_train_val))[0]
        x_train=x_train_val[train_idx]
        y_train=y_train_val[train_idx]
        x_val=x_train_val[val_idx]
        y_val=y_train_val[val_idx]
        x_test=x[test_idx]
        y_test=y[test_idx]

        scaler=StandardScaler()
        train_features=x_train
        B,C,L=train_features.shape
        reshaped_train_features=train_features.transpose(0,2,1).reshape(-1,C)

        scaler.fit(reshaped_train_features)
        x_train=self.apply_scaling(x_train,scaler)
        x_val=self.apply_scaling(x_val,scaler)
        x_test=self.apply_scaling(x_test,scaler)

        if flag=='TRAIN':
            return x_train,y_train
        elif flag=='VALI':
            return x_val,y_val
        elif flag=='TEST':
            return x_test,y_test