import cv2
import random
import pandas as pd
import numpy as np

col_names = []
for i in range(80*80):
    col_names.append(f'px_{i+1}')

col_names.append('label')
df = pd.DataFrame(columns=col_names)
index = 0

for i in range(6):
    img = cv2.imread(f'PL{i+1}.png')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.medianBlur(img, 3)
    img = cv2.resize(img,(80,80))
    _,img = cv2.threshold(img,150,255,cv2.THRESH_BINARY)
    # Define a 5x5 rectangular kernel
    kernel = np.ones((5, 5), np.uint8)

    # Apply erosion
    img = cv2.erode(img, kernel, iterations=1)
    print(img.shape)
    
    (h, w) = img.shape[:2]

    center = (w // 2, h // 2)

    for j in range(400):
        # Define the rotation angle (in degrees, positive for counter-clockwise) and scale
        angle = (random.random()-0.5)*10 # Rotate 45 degrees counter-clockwise
        scale = 1.0 - (random.random()-0.5)*0.4 # No scaling

        # Get the 2D rotation matrix
        M = cv2.getRotationMatrix2D(center, angle, scale)
        rot = cv2.warpAffine(img, M, (w, h))
        cv2.imwrite(f'dataset/PL{i+1}_{j+1}.png', rot)
        line = rot.flatten().tolist()
        line.append(i)
        df.loc[index] = line
        index +=1


    # cv2.imshow('imagem',img)
    # cv2.waitKey(0)
# df.drop(['Unnamed: 0'], axis='columns', inplace=True)
df.to_csv('dataset.csv', sep=',', index=False)
