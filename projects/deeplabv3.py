import cv2
import torch
import numpy as np

from torchvision import transforms
from torchvision.models.segmentation import (
    deeplabv3_mobilenet_v3_large,
    DeepLabV3_MobileNet_V3_Large_Weights
)

# =========================
# 모델 로드
# =========================
weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT

model = deeplabv3_mobilenet_v3_large(weights=weights)
model.eval()

# =========================
# 이미지 불러오기
# =========================
frame = cv2.imread("../data/hq720.jpg")

# OpenCV(BGR) → RGB
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# =========================
# 전처리
# =========================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

input_tensor = transform(rgb)
input_batch = input_tensor.unsqueeze(0)

# =========================
# Segmentation 수행
# =========================
with torch.no_grad():

    output = model(input_batch)["out"][0]

# 각 픽셀별 class 선택
output_predictions = output.argmax(0).byte().cpu().numpy()

# =========================
# 클래스 시각화
# =========================

mask = np.zeros_like(frame)

# VOC Class
# 7 = car
# 15 = person

# 자동차 → 빨강
mask[output_predictions == 7] = [0, 0, 255]

# 사람 → 초록
mask[output_predictions == 15] = [0, 255, 0]

# overlay
blended = cv2.addWeighted(
    frame,
    0.7,
    mask,
    0.5,
    0
)

# 결과 출력
result = np.hstack((frame, blended))

result = cv2.resize(
    result,
    None,
    fx=0.8,
    fy=0.8
)

print(np.unique(output_predictions))

cv2.imshow("Segmentation", result)

cv2.waitKey(0)
cv2.destroyAllWindows()