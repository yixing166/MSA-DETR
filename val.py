import warnings
warnings.filterwarnings('ignore')
from ultralytics import RTDETR

if __name__ == '__main__':
    model = RTDETR('/root/hu/RTDETR-main66/runs/distill/AI-TOD-cwd-exp92/weights/best.pt')
    #model = RTDETR('/root/Public/xuesheng/LI/RTDETR-main/weights/try/rtdetr-RGCSPELAN-ASF-Dynamic-xin/weights/best.pt')
    model.val(data='/root/hu/RTDETR-main66/dataset/dataai.yaml',
              split='val',
              imgsz=640,
              batch=1,
            #   save_json=True, # if you need to cal coco metrice
              project='runs/val/AITOD',
              name='AI-TOD-cwd-exp92',
              )