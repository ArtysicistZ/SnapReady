"""Module 3 - Finish: frame the portrait and prepare an edited white-background preview."""

import logging

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from check import CHIN, FOREHEAD, LEFT_EYE, NOSE_BRIDGE, RIGHT_EYE, download_model

SEGMENTER_MODEL = "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
PORTRAIT_MODEL = "image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite"

PHOTO_SIZE = 600         # 2 x 2 inches at 300 dpi
HEAD_HEIGHT = 0.54       # leave room above the hair; target head height 50-69%
MAX_HEAD_HEIGHT = 0.69   # largest estimated head fraction for a tighter upload crop
EYES_FROM_TOP = 0.44     # eye line 56% from the bottom
CROWN_FACTOR = 1.22      # chin-to-crown / chin-to-forehead-landmark (the landmark is below the hair)
HIGH_RES_SIZE = 1200     # render large source images before area downsampling
MATTE_SIGMA = 1.5        # edge smoothing, in pixels of the final photo
TIGHT_UPLOAD_MESSAGE = ("This photo is too tightly cropped. Upload a wider original "
                        "with more room around your head and shoulders.")


class Finisher:
    def __init__(self):
        self.multiclass = True
        try:
            self.segmenter = self.load_segmenter(PORTRAIT_MODEL)
        except (OSError, RuntimeError, ValueError) as error:
            logging.getLogger(__name__).warning("Using the original portrait model: %s", error)
            self.multiclass = False
            self.segmenter = self.load_segmenter(SEGMENTER_MODEL)

    @staticmethod
    def load_segmenter(model):
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=download_model(model)),
            output_confidence_masks=True,
        )
        return vision.ImageSegmenter.create_from_options(options)

    def __call__(self, bgr, points, *, fit_upload=False):
        """Photo and its face landmarks -> PHOTO_SIZE x PHOTO_SIZE passport photo."""
        # Crop the full-resolution source before segmentation. Keep extra resolution when
        # the camera provides it, then downsample with an area filter.
        left_eye = points[list(LEFT_EYE)].mean(axis=0)
        right_eye = points[list(RIGHT_EYE)].mean(axis=0)
        eyes_center = (left_eye + right_eye) / 2
        dx, dy = right_eye - left_eye
        angle = np.degrees(np.arctan2(dy, dx))
        head_px = CROWN_FACTOR * np.linalg.norm(points[CHIN] - points[FOREHEAD])
        source_crop = head_px / HEAD_HEIGHT
        height, width = bgr.shape[:2]
        if fit_upload:
            # A portrait upload can fit a tighter square than the live camera
            # target. Keep the eye line fixed and use only pixels in the file.
            corners_per_pixel = np.array([[[-0.5, -EYES_FROM_TOP], [0.5, -EYES_FROM_TOP],
                                           [-0.5, 1 - EYES_FROM_TOP], [0.5, 1 - EYES_FROM_TOP]]])
            unrotate = cv2.getRotationMatrix2D((0, 0), -angle, 1)
            offsets = cv2.transform(corners_per_pixel, unrotate)[0]
            to_near_edges = (eyes_center - 0.5) / -offsets.min(axis=0)
            to_far_edges = (np.array([width - 1, height - 1]) - eyes_center) / offsets.max(axis=0)
            source_crop = min(source_crop, to_near_edges.min(), to_far_edges.min())
            if source_crop < head_px / MAX_HEAD_HEIGHT:
                raise ValueError(TIGHT_UPLOAD_MESSAGE)
        work_size = HIGH_RES_SIZE if source_crop > HIGH_RES_SIZE else PHOTO_SIZE
        scale = work_size / source_crop

        transform = cv2.getRotationMatrix2D(tuple(eyes_center), angle, scale)
        transform[:, 2] += np.array([work_size / 2, EYES_FROM_TOP * work_size]) - eyes_center

        corners = np.array([[[0, 0], [work_size, 0],
                             [0, work_size], [work_size, work_size]]], np.float32)
        source_corners = cv2.transform(corners, cv2.invertAffineTransform(transform))[0]
        if (source_corners.min(axis=0) < 0).any() or (source_corners.max(axis=0) > [width, height]).any():
            if fit_upload:
                raise ValueError(TIGHT_UPLOAD_MESSAGE)
            raise ValueError("Move back to fit your head and shoulders")

        photo = cv2.warpAffine(bgr, transform, (work_size, work_size),
                               flags=cv2.INTER_LINEAR)

        # A real light backdrop preserves natural hair edges and avoids compositing artifacts.
        if not self.has_plain_background(photo):
            photo = self.replace_background(photo, points, transform)

        if work_size > PHOTO_SIZE:
            photo = cv2.resize(photo, (PHOTO_SIZE, PHOTO_SIZE), interpolation=cv2.INTER_AREA)
        return photo

    @staticmethod
    def has_plain_background(photo):
        height, width = photo.shape[:2]
        edge = max(1, width // 10)
        upper = max(1, height * 3 // 5)
        background = np.concatenate((photo[:upper, :edge].reshape(-1, 3),
                                     photo[:upper, -edge:].reshape(-1, 3)))
        return (background.mean(axis=0).min() >= 215
                and background.std(axis=0).max() < 25
                and np.ptp(background, axis=1).mean() < 15)

    def replace_background(self, photo, points, transform):
        rgb = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
        result = self.segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if self.multiclass:
            # Class zero is the background. Its complement includes hair, skin,
            # clothing and accessories, with intermediate values at the edges.
            confidence = 1 - result.confidence_masks[0].numpy_view().squeeze()
        else:
            confidence = result.confidence_masks[-1].numpy_view().squeeze()
        _, regions = cv2.connectedComponents((confidence > 0.25).astype(np.uint8))
        face = cv2.transform(points[None].astype(np.float32), transform)[0]
        nose_x, nose_y = face[NOSE_BRIDGE].astype(int)
        nose_x = int(np.clip(nose_x, 0, photo.shape[1] - 1))
        nose_y = int(np.clip(nose_y, 0, photo.shape[0] - 1))
        label = regions[nose_y, nose_x]
        if label == 0:
            return photo

        person = (regions == label).astype(np.float32)
        if self.multiclass:
            alpha = np.clip((confidence - 0.25) / 0.55, 0, 1) * person
            # Smooth the opacity transition at the cutout edge. Clamp the
            # faint tails to keep the background white and the portrait opaque.
            sigma = MATTE_SIGMA * photo.shape[0] / PHOTO_SIZE
            alpha = cv2.GaussianBlur(alpha, (0, 0), sigma)
            alpha = np.clip((alpha - 0.025) / 0.95, 0, 1)
            alpha = alpha * alpha * (3 - 2 * alpha)
        else:
            alpha = np.clip((confidence - 0.35) / 0.45, 0, 1) * person
            alpha = self.refine_legacy_mask(alpha, face)
        return np.rint(photo * alpha[..., None] + 255 * (1 - alpha[..., None])).astype(np.uint8)

    @staticmethod
    def refine_legacy_mask(alpha, face):
        # The original selfie mask can include a dark doorway beside the lower cheek and
        # neck. Below the ears, the detected face outline gives a safer limit.
        # Fade the limit in and out so it cannot leave a horizontal cut line.
        yy, xx = np.indices(alpha.shape)
        for landmarks in ([323, 361, 288, 397], [93, 132, 58, 172]):
            outline = face[landmarks]
            boundary = np.interp(yy, outline[:, 1], outline[:, 0])
            start = outline[0, 1] + 10
            end = outline[-1, 1] + 5
            strength = np.clip((yy - start) / 3, 0, 1) * np.clip((end - yy) / 5, 0, 1)
            if outline[0, 0] > face[NOSE_BRIDGE, 0]:
                inside = np.clip((boundary + 3 - xx) / 2, 0, 1)
            else:
                inside = np.clip((xx - boundary + 3) / 2, 0, 1)
            alpha *= 1 - strength * (1 - inside)

        # Remove small isolated mask fragments around the jaw.
        count, components, stats, _ = cv2.connectedComponentsWithStats((alpha > 0.2).astype(np.uint8))
        for component in range(1, count):
            if stats[component, cv2.CC_STAT_AREA] < 16:
                alpha[components == component] = 0
        return cv2.GaussianBlur(alpha, (0, 0), 0.6)
