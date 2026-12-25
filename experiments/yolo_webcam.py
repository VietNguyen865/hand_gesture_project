"""Chạy YOLO phát hiện tay và ResNet18 phân loại cử chỉ trên webcam."""

import argparse
import ctypes
from ctypes import wintypes
from collections import deque
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = PROJECT_ROOT / "models"


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class INPUTUNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("union",)
    _fields_ = [("type", wintypes.DWORD), ("union", INPUTUNION)]


def parse_args():
    parser = argparse.ArgumentParser(description="Chạy YOLO detection trên webcam")
    parser.add_argument(
        "--weights",
        type=Path,
        default=WEIGHTS_DIR / "yolov8n_hand_512_best.pt",
        help="Weight YOLO, mặc định trong thư mục models của project",
    )
    parser.add_argument(
        "--resnet-weights",
        type=Path,
        default=WEIGHTS_DIR / "resnet18_seed42_best.pt",
        help="Weight ResNet18, mặc định trong thư mục models của project",
    )
    parser.add_argument("--camera", type=int, default=0, help="Chỉ số webcam")
    parser.add_argument("--imgsz", type=int, default=512, help="Kích thước YOLO inference")
    parser.add_argument(
        "--display-width",
        type=int,
        default=480,
        help="Chiều rộng cửa sổ webcam, mặc định 480 pixel",
    )
    parser.add_argument(
        "--classifier-size",
        type=int,
        default=224,
        help="Kích thước crop đưa vào ResNet18, theo notebook ResNet",
    )
    parser.add_argument("--conf", type=float, default=0.8, help="Ngưỡng confidence")
    parser.add_argument(
        "--pdf",
        type=Path,
        help="PDF cần điều khiển. Bỏ trống để chỉ chạy nhận diện webcam.",
    )
    parser.add_argument(
        "--stable-frames",
        type=int,
        default=5,
        help="Số frame liên tiếp cần cùng nhãn trước khi chuyển trang",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Thiết bị chạy model: auto, cpu hoặc số GPU như 0",
    )
    return parser.parse_args()


def load_resnet(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    labels = list(checkpoint["labels"])
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(labels))
    model = model.to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, labels, checkpoint


def classify_crop(model, crop, image_size, labels, device):
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    height, width = crop_rgb.shape[:2]
    side = max(height, width)
    padded = np.full((side, side, 3), 128, dtype=np.uint8)
    offset_x = (side - width) // 2
    offset_y = (side - height) // 2
    padded[offset_y:offset_y + height, offset_x:offset_x + width] = crop_rgb
    crop_pil = Image.fromarray(padded).resize(
        (image_size, image_size), Image.Resampling.BILINEAR
    )
    image_array = np.array(crop_pil, dtype=np.float32) / 255.0
    # Checkpoint không lưu mean/std, nên dùng chuẩn ImageNet của ResNet18 pretrained.
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    image_array = (image_array - mean) / std
    image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        logits = model(image_tensor.to(device))
        probabilities = torch.softmax(logits, dim=1)[0]
    class_id = int(probabilities.argmax())
    return class_id, float(probabilities[class_id])


def open_pdf_and_find_window(pdf_path):
    pdf_path = pdf_path.expanduser().resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy PDF: {pdf_path}")

    os.startfile(str(pdf_path))
    user32 = ctypes.windll.user32
    title_part = pdf_path.stem.casefold()
    window = {"handle": None, "title": ""}
    callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    def find_window(handle, _):
        if not user32.IsWindowVisible(handle):
            return True
        length = user32.GetWindowTextLengthW(handle)
        if length == 0:
            return True
        title = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(handle, title, length + 1)
        if title_part in title.value.casefold():
            window["handle"] = handle
            window["title"] = title.value
            return False
        return True

    callback = callback_type(find_window)
    deadline = time.perf_counter() + 30
    while time.perf_counter() < deadline and window["handle"] is None:
        user32.EnumWindows(callback, 0)
        if window["handle"] is None:
            time.sleep(0.25)
    if window["handle"] is None:
        raise RuntimeError(
            f"Không tìm thấy cửa sổ PDF có tên chứa {pdf_path.stem!r}. "
            "Mở PDF trong trình đọc PDF rồi chạy lại."
        )
    return window["handle"], window["title"]


def send_pdf_key(window_handle, key_codes):
    user32 = ctypes.windll.user32
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT
    if not user32.IsWindow(window_handle):
        return False
    if isinstance(key_codes, int):
        key_codes = (key_codes,)

    camera_window = user32.FindWindowW(None, "YOLO webcam test")
    if not user32.SetForegroundWindow(window_handle):
        return False
    deadline = time.perf_counter() + 0.5
    while user32.GetForegroundWindow() != window_handle and time.perf_counter() < deadline:
        time.sleep(0.01)
    if user32.GetForegroundWindow() != window_handle:
        if camera_window and user32.IsWindow(camera_window):
            user32.SetForegroundWindow(camera_window)
        return False

    keyboard_inputs = []
    for key_code in key_codes:
        keyboard_inputs.append(INPUT(type=1, ki=KEYBDINPUT(key_code, 0, 0, 0, 0)))
    for key_code in reversed(key_codes):
        keyboard_inputs.append(INPUT(type=1, ki=KEYBDINPUT(key_code, 0, 0x0002, 0, 0)))
    input_array = (INPUT * len(keyboard_inputs))(*keyboard_inputs)
    sent = user32.SendInput(len(input_array), input_array, ctypes.sizeof(INPUT))
    if sent != len(input_array):
        if camera_window and user32.IsWindow(camera_window):
            user32.SetForegroundWindow(camera_window)
        return False
    time.sleep(0.05)
    if camera_window and user32.IsWindow(camera_window):
        user32.SetForegroundWindow(camera_window)
    return True


def main():
    args = parse_args()
    weights = args.weights.expanduser().resolve()
    resnet_weights = args.resnet_weights.expanduser().resolve()

    if not weights.is_file():
        raise FileNotFoundError(f"Không tìm thấy weight YOLO: {weights}")
    if not resnet_weights.is_file():
        raise FileNotFoundError(f"Không tìm thấy weight ResNet18: {resnet_weights}")
    if args.imgsz <= 0:
        raise ValueError("imgsz phải lớn hơn 0.")
    if args.display_width <= 0:
        raise ValueError("display-width phải lớn hơn 0.")
    if args.classifier_size <= 0:
        raise ValueError("classifier-size phải lớn hơn 0.")
    if not 0 < args.conf <= 1:
        raise ValueError("conf phải nằm trong khoảng (0, 1].")
    if args.stable_frames < 1:
        raise ValueError("stable-frames phải lớn hơn 0.")

    if args.device == "auto":
        device = 0 if torch.cuda.is_available() else "cpu"
        torch_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    elif args.device.isdigit():
        device = args.device
        torch_device = torch.device(f"cuda:{args.device}")
    else:
        device = args.device
        torch_device = torch.device(args.device)

    detector = YOLO(str(weights))
    train_args = detector.ckpt.get("train_args", {}) if detector.ckpt else {}
    classifier, labels, resnet_checkpoint = load_resnet(resnet_weights, torch_device)
    label_names = {
        "like": "thumbs_up",
        "dislike": "thumbs_down",
        "stop": "stop_palm",
    }
    display_labels = [label_names.get(label, label) for label in labels]

    print("Weight YOLO:", weights)
    print("Weight ResNet18:", resnet_weights)
    print("YOLO task/classes:", detector.task, detector.names)
    print("Img size YOLO:", args.imgsz)
    print("Img size ResNet crop:", args.classifier_size)
    print("Thứ tự lớp ResNet:", labels)
    print("Validation Macro-F1 trong checkpoint:",
          f"{resnet_checkpoint.get('validation_macro_f1', float('nan')):.4f}")
    print("Thiết bị:", device)
    pdf_window = None
    if args.pdf is not None:
        pdf_window, pdf_title = open_pdf_and_find_window(args.pdf)
        print("PDF đang điều khiển:", pdf_title)
        print("thumbs_up → trang kế; thumbs_down → trang trước.")
        print("ok → F11 toàn màn hình; stop_palm → Esc thoát trình chiếu.")
    print("Nhấn Q hoặc Esc trên cửa sổ camera để thoát.")

    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError(
            f"Không mở được webcam index {args.camera}. "
            "Thử đóng ứng dụng khác đang dùng camera hoặc đổi --camera."
        )

    previous_time = time.perf_counter()
    gesture_history = deque(maxlen=args.stable_frames)
    last_slide_gesture = None
    slide_status = ""
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Không đọc được frame từ webcam.")
                break

            start_time = time.perf_counter()
            result = detector.predict(
                frame,
                imgsz=args.imgsz,
                conf=args.conf,
                device=device,
                verbose=False,
            )[0]
            detector_ms = (time.perf_counter() - start_time) * 1000
            detection_count = len(result.boxes) if result.boxes is not None else 0

            preview = frame.copy()
            resnet_start = time.perf_counter()
            frame_gestures = []
            if result.boxes is not None:
                frame_height, frame_width = frame.shape[:2]
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x1 = max(0, int(np.floor(x1)))
                    y1 = max(0, int(np.floor(y1)))
                    x2 = min(frame_width, int(np.ceil(x2)))
                    y2 = min(frame_height, int(np.ceil(y2)))
                    if x2 <= x1 or y2 <= y1:
                        continue

                    class_id, class_confidence = classify_crop(
                        classifier,
                        frame[y1:y2, x1:x2],
                        args.classifier_size,
                        labels,
                        torch_device,
                    )
                    detector_confidence = float(box.conf[0])
                    gesture = display_labels[class_id]
                    frame_gestures.append((detector_confidence, gesture))
                    label = (
                        f"hand {detector_confidence:.2f} | "
                        f"{gesture} {class_confidence:.2f}"
                    )
                    cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    text_y = max(22, y1 - 8)
                    cv2.putText(
                        preview,
                        label,
                        (x1, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 0, 0),
                        2,
                        cv2.LINE_AA,
                    )

            resnet_ms = (time.perf_counter() - resnet_start) * 1000
            current_gesture = (
                max(frame_gestures, key=lambda item: item[0])[1]
                if frame_gestures else None
            )
            if pdf_window is not None:
                gesture_history.append(current_gesture)
                same_gesture = (
                    len(gesture_history) == args.stable_frames
                    and len(set(gesture_history)) == 1
                )
                if same_gesture:
                    stable_gesture = gesture_history[0]
                    key_by_gesture = {
                        "thumbs_up": 0x27,
                        "thumbs_down": 0x25,
                        "stop_palm": 0x1B,
                        "ok": 0x7A,  # F11
                    }
                    action_names = {
                        "thumbs_up": "next page",
                        "thumbs_down": "previous page",
                        "stop_palm": "exit presentation (Esc)",
                        "ok": "full screen (F11)",
                    }
                    if stable_gesture not in key_by_gesture:
                        last_slide_gesture = None
                    elif stable_gesture != last_slide_gesture:
                        if send_pdf_key(pdf_window, key_by_gesture[stable_gesture]):
                            slide_status = f"PDF key: {action_names[stable_gesture]}"
                            last_slide_gesture = stable_gesture
                        else:
                            slide_status = "PDF: gửi phím thất bại"

            current_time = time.perf_counter()
            fps = 1 / max(current_time - previous_time, 1e-6)
            previous_time = current_time
            status = (
                f"{args.imgsz} | conf={args.conf:.2f} | "
                f"box={detection_count} | {fps:.1f} FPS"
            )
            cv2.putText(
                preview,
                status,
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            timing = f"YOLO {detector_ms:.0f}ms | ResNet {resnet_ms:.0f}ms"
            cv2.putText(
                preview,
                timing,
                (12, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            if slide_status:
                cv2.putText(
                    preview,
                    slide_status,
                    (12, 78),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            display_scale = min(1.0, args.display_width / preview.shape[1])
            display_size = (
                int(preview.shape[1] * display_scale),
                int(preview.shape[0] * display_scale),
            )
            display_preview = cv2.resize(
                preview, display_size, interpolation=cv2.INTER_AREA
            )
            cv2.imshow("YOLO webcam test", display_preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
