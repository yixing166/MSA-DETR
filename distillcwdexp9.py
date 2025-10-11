import warnings
warnings.filterwarnings('ignore')
import argparse, yaml, copy
from ultralytics.models.rtdetr.distill import RTDETRDistiller

if __name__ == '__main__':
    param_dict = {
        # origin
        'model': './rtdetrr18.yaml',
        'data':'./data.yaml',
        'imgsz': 640,
        'epochs': 250,
        'batch': 2,
        'workers': 4,
        'cache': False,
        # 'device': '0,1', # 指定显卡或者多卡参考正常训练的教程.
        'project':'runs/distill',
        'name':'cwd-exp9',
        
        # distill
        'prune_model': False,
        'teacher_weights': './weights/best.pt',
        'teacher_cfg': './rtdetr-ABC.yaml',
        'kd_loss_type': 'feature',
        'kd_loss_decay': 'constant',
        'kd_loss_epoch': 1.0,
        
        'logical_loss_type': 'l2', # logical、mutillogical
        'logical_loss_ratio': 1,
        
        'teacher_kd_layers': '17, 19, 21, 23',
        'student_kd_layers': '17, 19, 21, 23',
        'feature_loss_type': 'cwd', # mimic、mgd、cwd、chsim、sp
        'feature_loss_ratio': 0.08
    }
    
    model = RTDETRDistiller(overrides=param_dict)
    model.distill()