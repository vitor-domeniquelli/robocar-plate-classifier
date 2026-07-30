import sys
import cv2
import numpy as np
import tensorflow as tf
import numpy as np

# Recreate the exact same model, including its weights and the optimizer
dnn_model = tf.keras.models.load_model('dnn_model.keras')

plates = ['Frente','Esquerda','Direita', 'P_esquerda','P_frente', 'P_direita']

def main(argv):
    for i in range(40):
        src = cv2.imread(f'images/{i+1}.png')
        # Check if image is loaded fine
        
        gray_ = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        
        gray = cv2.medianBlur(gray_, 5)    
        
        rows = gray.shape[0]
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, rows / 8,
                                param1=300, param2=90,
                                minRadius=3, maxRadius=160)
        
        
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for i in circles[0, :]:
                center = (i[0], i[1])
                # circle center
                cv2.circle(src, center, 1, (0, 100, 100), 3)
                # circle outline
                radius = i[2]
                cv2.circle(src, center, radius, (255, 0, 255), 3)
                lb1 = max(center[0]-(radius+round(0.25*radius)),0)
                lb2 = max(center[1]-(radius+round(0.25*radius)),0)
                ub1 = min(center[0]+(radius+round(0.25*radius)),src.shape[1])
                ub2 = min(center[1]+(radius+round(0.25*radius)),src.shape[0])
                cv2.rectangle(src,(lb1,lb2),(ub1,ub2),(0,255,0),3)
                # print([lb1,ub1, lb2,ub2])
                in_img = gray_[lb2:ub2, lb1:ub1]
                center = (in_img.shape[0]//2,in_img.shape[1]//2)
                for i in range(in_img.shape[1]):
                    for j in range(in_img.shape[0]):
                        if ((i-center[0])**2 + (j-center[1])**2)**0.5 > radius-2:
                            in_img[i,j] = 0

                in_img = cv2.resize(in_img,(80,80))
                _,in_img = cv2.threshold(in_img,127,255,cv2.THRESH_BINARY)

                inp = in_img.flatten()/255.
                inp = np.array([inp])
                # inp = inp.reshape(-1, 80, 80, 1)
                print(inp.shape)
                P = dnn_model(inp)
                prediction = np.argmax(P)
                print(P)
                print(plates[prediction])

        
        cv2.imshow("detected circles", cv2.resize(src,(src.shape[1]//2,src.shape[0]//2)))
        cv2.imshow("plate", in_img)
        cv2.waitKey(0)
    
    return 0
if __name__ == "__main__":
    main(sys.argv[1:])
