import sys
import cv2
import numpy as np
import tensorflow as tf
import numpy as np
import time

# Recreate the exact same model, including its weights and the optimizer
dnn_model = tf.keras.models.load_model('dnn_model.keras')
plates = ['Frente','Esquerda','Direita', 'P_esquerda','P_frente', 'P_direita']

cap = cv2.VideoCapture('Video Teste Placas - RoboCar 2025.mp4')
#cap = cv2.VideoCapture(0)

kernel = np.ones((5, 5), np.uint8)

def main(argv):
    infer_time = 0.0
    while True:
        ret, src = cap.read()
        t0 = time.perf_counter()
        src = cv2.resize(src,(src.shape[1]//2,src.shape[0]//2))
        # Check if image is loaded fine
        
        gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        
        gray = cv2.medianBlur(gray, 3)    
        
        rows = gray.shape[0]
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT_ALT, 1, rows / 8,
                                param1=120, param2=0.98,
                                minRadius=20, maxRadius=80)
        
        
        if circles is not None:
            circles = np.uint16(np.around(circles))
            max_radius = -1
            for i in circles[0, :]:
                radius = i[2]
                if radius > max_radius:
                    best = i
            
            i = best
            center = (i[0], i[1])
            # circle center
            # cv2.circle(src, center, 1, (0, 100, 100), 3)
            # circle outline
            radius = i[2]
            # cv2.circle(src, center, radius, (255, 0, 255), 3)
            lb1 = max(center[0]-(radius+round(0.25*radius)),0)
            lb2 = max(center[1]-(radius+round(0.25*radius)),0)
            ub1 = min(center[0]+(radius+round(0.25*radius)),src.shape[1])
            ub2 = min(center[1]+(radius+round(0.25*radius)),src.shape[0])
            cv2.rectangle(src,(lb1,lb2),(ub1,ub2),(0,255,0),3)
            # print([lb1,ub1, lb2,ub2])
            in_img = gray[lb2:ub2, lb1:ub1]
            radius = 80*radius/in_img.shape[0]

            in_img = cv2.resize(in_img,(80,80))
            _,in_img = cv2.threshold(in_img,150,255,cv2.THRESH_BINARY)

            center = (40,40)
            for i in range(in_img.shape[1]):
                for j in range(in_img.shape[0]):
                    if ((i-center[0])**2 + (j-center[1])**2)**0.5 > radius:
                        in_img[j,i] = 0

            # Apply erosion
            in_img = cv2.erode(in_img, kernel, iterations=1)

            inp = in_img.flatten()/255.
            inp = np.array([inp])
            inp = inp.reshape(-1, 80, 80, 1)
            # print(inp.shape)
            t1 = time.perf_counter()
            P = dnn_model(inp)
            infer_time = time.perf_counter()-t1
            prediction = np.argmax(P)
            # print(P)
            cv2.putText(src, plates[prediction], (lb1, lb2-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)
            print(plates[prediction])
            cv2.imshow("plate", in_img)

        interval = 1000*(time.perf_counter() - t0)
        print(f'Total time: {interval:.3f}, Infer time: {infer_time:.3f}')
        cv2.imshow("Feed", src)
        if cv2.waitKey(max(1,round(33-interval))) & 0xFF == ord('q'):
            break
    
    return 0
if __name__ == "__main__":
    main(sys.argv[1:])
