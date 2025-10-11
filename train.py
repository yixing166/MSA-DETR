import warnings
warnings.filterwarnings('ignore')
from ultralytics import RTDETR

if __name__ == '__main__':
      model = RTDETR(f'./weights/best.pt')
      # model.load('') # loading pretrain weights
      model.train(data='./dataset/data.yaml',
                cache=False,
                imgsz=640,
                epochs=250,
                batch=4,
                workers=4,
                device='0',
                # resume='', # last.pt path
                resume=True,
                project='runs,
                name='rtdetr-r18',)
