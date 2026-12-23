import cv2,numpy as np
def leafmask(bgr):
    lab=cv2.cvtColor(bgr,cv2.COLOR_BGR2LAB).astype(np.float32)
    b=np.concatenate([lab[:6].reshape(-1,3),lab[-6:].reshape(-1,3),lab[:,:6].reshape(-1,3),lab[:,-6:].reshape(-1,3)])
    d=lab-np.median(b,0); d[...,0]*=0.6
    d=np.clip(np.sqrt((d**2).sum(2))*3,0,255).astype(np.uint8)
    t,_=cv2.threshold(d,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    m=(d>max(t,36)).astype(np.uint8)*255
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    return cv2.dilate(m,np.ones((5,5),np.uint8))
