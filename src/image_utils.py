import cv2
import mediapy as media

from src.web_utils import get_image_url

# img2dataset downscales library_600x900.jpg to 300x450 with cv2.INTER_AREA.
# Reference: https://github.com/rom1504/img2dataset/blob/main/img2dataset/resizer.py
PRECOMPUTED_IMAGE_SIZE = (300, 450)
PRECOMPUTED_INTERPOLATION = cv2.INTER_AREA


def get_image(app_id, match_precomputed_pipeline=False):
    img = media.read_image(get_image_url(app_id))

    if match_precomputed_pipeline:
        img = cv2.resize(
            img,
            PRECOMPUTED_IMAGE_SIZE,
            interpolation=PRECOMPUTED_INTERPOLATION,
        )

    return img
