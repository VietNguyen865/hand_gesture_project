from typing import Iterable, Tuple
import cv2
import numpy as np
SHAPE_FEATURE_NAMES = (
    "area_ratio",
    "perimeter_normalized",
    "bbox_aspect_ratio",
    "extent",
    "solidity",
    "centroid_x_normalized",
    "centroid_y_normalized",
    "foreground_ratio",
    "segmentation_failed",
)


def _validate_image(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("image không được là None.")
    image = np.asarray(image)
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError("image phải là ảnh xám HxW hoặc ảnh màu HxWx3.")
    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError("Ảnh màu phải có đúng 3 kênh BGR.")
    if image.dtype != np.uint8:
        raise TypeError("image phải có dtype=np.uint8.")
    return image


def _to_binary_mask(mask: np.ndarray) -> np.ndarray:
    mask = _validate_image(mask)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    return np.where(mask > 0, 255, 0).astype(np.uint8)


def _resize_with_padding(
    image: np.ndarray,
    image_size: Tuple[int, int],
    interpolation: int,
) -> np.ndarray:
    target_width, target_height = image_size
    if target_width <= 0 or target_height <= 0:
        raise ValueError("image_size phải gồm width, height dương.")
    height, width = image.shape[:2]
    scale = min(target_width / width, target_height / height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=interpolation)
    canvas = np.zeros((target_height, target_width), dtype=np.uint8)
    x = (target_width - resized_width) // 2
    y = (target_height - resized_height) // 2
    canvas[y:y + resized_height, x:x + resized_width] = resized
    return canvas


def compute_shape_features(mask: np.ndarray) -> np.ndarray:
    binary = _to_binary_mask(mask)
    height, width = binary.shape
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = [contour for contour in contours if cv2.contourArea(contour) > 0]
    if not contours:
        failed = np.zeros(len(SHAPE_FEATURE_NAMES), dtype=np.float32)
        failed[-1] = 1.0
        return failed
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, closed=True))
    x, y, box_width, box_height = cv2.boundingRect(contour)
    box_area = max(1, box_width * box_height)
    hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(contour))))
    moments = cv2.moments(contour)
    if abs(moments["m00"]) > 1e-12:
        centroid_x = moments["m10"] / moments["m00"] / max(1, width)
        centroid_y = moments["m01"] / moments["m00"] / max(1, height)
    else:
        centroid_x = centroid_y = 0.0
    geometry = np.asarray(
        [
            area / max(1, height * width),
            perimeter / max(1, 2 * (height + width)),
            box_width / max(1, box_height),
            area / box_area,
            area / hull_area,
            centroid_x,
            centroid_y,
            cv2.countNonZero(binary) / max(1, binary.size),
            0.0,
        ],
        dtype=np.float32,
    )
    return geometry


def extract_hog_features(
    image: np.ndarray,
    input_mode: str = "gray",
    image_size: Tuple[int, int] = (128, 128),
    orientations: int = 9,
    pixels_per_cell: Tuple[int, int] = (8, 8),
    cells_per_block: Tuple[int, int] = (2, 2),
) -> np.ndarray:
    image = _validate_image(image)
    mode = input_mode.lower()
    if mode not in ("gray", "value", "mask"):
        raise ValueError("input_mode phải là 'gray', 'value' hoặc 'mask'.")
    if not isinstance(orientations, int) or orientations <= 0:
        raise ValueError("orientations phải là số nguyên dương.")
    if mode == "mask":
        feature_image = _to_binary_mask(image)
        interpolation = cv2.INTER_NEAREST
    elif mode == "value":
        if image.ndim != 3:
            raise ValueError("input_mode='value' yêu cầu ảnh màu BGR.")
        feature_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2]
        interpolation = cv2.INTER_AREA
    else:
        feature_image = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim == 3
            else image
        )
        interpolation = cv2.INTER_AREA
    cell_width, cell_height = map(int, pixels_per_cell)
    cells_x, cells_y = map(int, cells_per_block)
    window_width, window_height = map(int, image_size)
    if min(cell_width, cell_height, cells_x, cells_y) <= 0:
        raise ValueError("pixels_per_cell và cells_per_block phải dương.")
    if window_width % cell_width or window_height % cell_height:
        raise ValueError("image_size phải chia hết cho pixels_per_cell.")
    block_width = cell_width * cells_x
    block_height = cell_height * cells_y
    if window_width < block_width or window_height < block_height:
        raise ValueError("image_size nhỏ hơn kích thước một HOG block.")
    feature_image = _resize_with_padding(
        feature_image, (window_width, window_height), interpolation
    )
    descriptor = cv2.HOGDescriptor(
        (window_width, window_height),
        (block_width, block_height),
        (cell_width, cell_height),
        (cell_width, cell_height),
        orientations,
    )
    vector = descriptor.compute(feature_image)
    if vector is None:
        raise RuntimeError("OpenCV không tạo được HOG descriptor.")
    return vector.reshape(-1).astype(np.float32)


def extract_hog_features_batch(
    images: Iterable[np.ndarray], **hog_parameters
) -> np.ndarray:
    vectors = [extract_hog_features(image, **hog_parameters) for image in images]
    if not vectors:
        raise ValueError("images không được rỗng.")
    lengths = {vector.size for vector in vectors}
    if len(lengths) != 1:
        raise ValueError("Các ảnh tạo descriptor HOG có độ dài không đồng nhất.")
    return np.vstack(vectors).astype(np.float32)


def extract_raw_pixel_features(
    image: np.ndarray,
    image_size: Tuple[int, int] = (32, 32),
) -> np.ndarray:
    image = _validate_image(image)
    if image.ndim != 3:
        raise ValueError("Baseline pixel yêu cầu ảnh màu BGR.")
    width, height = map(int, image_size)
    if width <= 0 or height <= 0:
        raise ValueError("image_size phải gồm width, height dương.")
    interpolation = (
        cv2.INTER_AREA
        if width < image.shape[1] or height < image.shape[0]
        else cv2.INTER_LINEAR
    )
    resized = cv2.resize(image, (width, height), interpolation=interpolation)
    return resized.astype(np.float32).reshape(-1) / 255.0


def extract_raw_hsv_pixel_features(
    image: np.ndarray,
    image_size: Tuple[int, int] = (32, 32),
) -> np.ndarray:
    image = _validate_image(image)
    if image.ndim != 3:
        raise ValueError("Baseline HSV yêu cầu ảnh màu BGR đầu vào.")
    width, height = map(int, image_size)
    if width <= 0 or height <= 0:
        raise ValueError("image_size phải gồm width, height dương.")
    interpolation = (
        cv2.INTER_AREA
        if width < image.shape[1] or height < image.shape[0]
        else cv2.INTER_LINEAR
    )
    resized = cv2.resize(image, (width, height), interpolation=interpolation)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    return hsv.astype(np.float32).reshape(-1) / 255.0


def extract_raw_rgb_pixel_features(
    image: np.ndarray,
    image_size: Tuple[int, int] = (32, 32),
) -> np.ndarray:
    image = _validate_image(image)
    if image.ndim != 3:
        raise ValueError("Baseline RGB yêu cầu ảnh màu BGR đầu vào.")
    width, height = map(int, image_size)
    if width <= 0 or height <= 0:
        raise ValueError("image_size phải gồm width, height dương.")
    interpolation = (
        cv2.INTER_AREA
        if width < image.shape[1] or height < image.shape[0]
        else cv2.INTER_LINEAR
    )
    resized = cv2.resize(image, (width, height), interpolation=interpolation)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32).reshape(-1) / 255.0


def extract_raw_lab_pixel_features(
    image: np.ndarray,
    image_size: Tuple[int, int] = (32, 32),
) -> np.ndarray:
    image = _validate_image(image)
    if image.ndim != 3:
        raise ValueError("Baseline Lab yêu cầu ảnh màu BGR đầu vào.")
    width, height = map(int, image_size)
    if width <= 0 or height <= 0:
        raise ValueError("image_size phải gồm width, height dương.")
    interpolation = (
        cv2.INTER_AREA
        if width < image.shape[1] or height < image.shape[0]
        else cv2.INTER_LINEAR
    )
    resized = cv2.resize(image, (width, height), interpolation=interpolation)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    return lab.astype(np.float32).reshape(-1) / 255.0


def extract_raw_gray_pixel_features(
    image: np.ndarray,
    image_size: Tuple[int, int] = (32, 32),
) -> np.ndarray:
    image = _validate_image(image)
    width, height = map(int, image_size)
    if width <= 0 or height <= 0:
        raise ValueError("image_size phải gồm width, height dương.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    interpolation = (
        cv2.INTER_AREA
        if width < gray.shape[1] or height < gray.shape[0]
        else cv2.INTER_LINEAR
    )
    resized = cv2.resize(gray, (width, height), interpolation=interpolation)
    return resized.astype(np.float32).reshape(-1) / 255.0
