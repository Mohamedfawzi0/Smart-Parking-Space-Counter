import cv2
import pickle
import cvzone
import numpy as np
from datetime import datetime

cap = cv2.VideoCapture('carPark.mp4')

with open('CarParkPos', 'rb') as f:
    posList = pickle.load(f)

width, height = 107, 48

def checkParkingSpace(imgPro):
    spaceCounter = 0

    for pos in posList:
        x, y = pos
        imgCrop = imgPro[y:y + height, x:x + width]
        count = cv2.countNonZero(imgCrop)

        if count < 900:
            color = (0, 255, 0)
            thickness = 5
            spaceCounter += 1
        else:
            color = (0, 0, 255)
            thickness = 2

        cv2.rectangle(img, pos, (pos[0] + width, pos[1] + height), color, thickness)
        cvzone.putTextRect(img, str(count), (x, y + height - 3),
                           scale=1, thickness=2, offset=0, colorR=color)

    total = len(posList)
    text_main = "PARKING STATUS"
    text_sub = f"{spaceCounter}/{total} Available"

    overlay = img.copy()
    cv2.rectangle(overlay, (40, 10), (480, 90), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)

    cv2.putText(img, text_main, (60, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (180, 220, 255), 3, cv2.LINE_AA)

    cv2.putText(img, text_sub, (80, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 100), 4, cv2.LINE_AA)

    time_text = datetime.now().strftime('%H:%M:%S')
    cv2.putText(img, f'Time: {time_text}', (img.shape[1] - 300, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)


while True:
    if cap.get(cv2.CAP_PROP_POS_FRAMES) == cap.get(cv2.CAP_PROP_FRAME_COUNT):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    success, img = cap.read()
    if not success:
        break

    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgBlur = cv2.GaussianBlur(imgGray, (3, 3), 1)
    imgThreshold = cv2.adaptiveThreshold(imgBlur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY_INV, 25, 16)
    imgMedian = cv2.medianBlur(imgThreshold, 5)
    kernel = np.ones((3, 3), np.uint8)
    imgDilate = cv2.dilate(imgMedian, kernel, iterations=1)

    checkParkingSpace(imgDilate)
    cv2.imshow("ParkEye ", img)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
