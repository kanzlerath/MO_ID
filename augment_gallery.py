import os
import argparse
from typing import List

import cv2
import numpy as np


def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)


def random_rotate(image: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    h, w = image.shape[:2]
    angle = np.random.uniform(-max_angle, max_angle)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT101)
    return rotated


def random_shift(image: np.ndarray, max_shift_ratio: float = 0.05) -> np.ndarray:
    h, w = image.shape[:2]
    max_dx = int(w * max_shift_ratio)
    max_dy = int(h * max_shift_ratio)
    dx = np.random.randint(-max_dx, max_dx + 1)
    dy = np.random.randint(-max_dy, max_dy + 1)

    M = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT101)
    return shifted


def random_brightness_contrast(image: np.ndarray,
                               alpha_range=(0.8, 1.2),
                               beta_range=(-20, 20)) -> np.ndarray:
    alpha = np.random.uniform(*alpha_range)
    beta = np.random.uniform(*beta_range)
    img = image.astype(np.float32) * alpha + beta
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def random_blur_or_noise(image: np.ndarray,
                         blur_prob: float = 0.5) -> np.ndarray:
    img = image.copy()
    if np.random.rand() < blur_prob:
        ksize = np.random.choice([3, 5])
        img = cv2.GaussianBlur(img, (ksize, ksize), 0)
    else:
        noise = np.random.normal(0, 8, img.shape).astype(np.int16)
        img = img.astype(np.int16) + noise
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def augment_image(image: np.ndarray, num_variants: int) -> List[np.ndarray]:
    variants = []
    for _ in range(num_variants):
        img = image.copy()

        ops = [random_rotate, random_shift, random_brightness_contrast, random_blur_or_noise]
        np.random.shuffle(ops)

        num_ops = np.random.randint(2, len(ops) + 1)
        for op in ops[:num_ops]:
            img = op(img)

        variants.append(img)
    return variants


def process_image(input_path: str, output_dir: str, num_variants: int, target_size: int = 224):
    base_name = os.path.basename(input_path)
    name, _ = os.path.splitext(base_name)

    person_dir = os.path.join(output_dir, name)
    ensure_dir(person_dir)

    img = cv2.imread(input_path)
    if img is None:
        print(f"[WARN] Не удалось прочитать {input_path}, пропуск.")
        return

    img = cv2.resize(img, (target_size, target_size))

    # сохраняем оригинал
    orig_path = os.path.join(person_dir, "img_0.jpg")
    cv2.imwrite(orig_path, img)

    # аугментированные версии
    variants = augment_image(img, num_variants=num_variants)
    for i, v in enumerate(variants, start=1):
        out_path = os.path.join(person_dir, f"img_{i}.jpg")
        cv2.imwrite(out_path, v)

    print(f"[INFO] {name}: сохранено {1 + num_variants} изображений в {person_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Генерация аугментированных галерей лиц из одиночных портретов"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default="data/gallery_raw",
        help="Каталог с сырыми портретами (по одному файлу на человека)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="data/gallery",
        help="Каталог для готовых галерей (personXX/img_*.jpg)"
    )
    parser.add_argument(
        "--variants", "-n",
        type=int,
        default=7,
        help="Количество аугментированных версий для каждого человека (без учёта оригинала)"
    )
    parser.add_argument(
        "--size",
        type=int,
        default=224,
        help="Размер стороны квадрата (width=height=size) для итоговых изображений"
    )

    args = parser.parse_args()

    input_dir = args.input
    output_dir = args.output
    num_variants = args.variants
    target_size = args.size

    if not os.path.isdir(input_dir):
        print(f"[ERROR] Каталог '{input_dir}' не найден.")
        return

    ensure_dir(output_dir)

    exts = (".jpg", ".jpeg", ".png", ".bmp")
    files = [os.path.join(input_dir, f)
             for f in os.listdir(input_dir)
             if f.lower().endswith(exts)]

    if not files:
        print(f"[WARN] В каталоге '{input_dir}' не найдено файлов с изображениями.")
        return

    print(f"[INFO] Найдено {len(files)} исходных портретов.")
    for path in files:
        process_image(path, output_dir, num_variants, target_size=target_size)

    print("[INFO] Готово. Теперь можно использовать каталог с галереей в системе распознавания.")


if __name__ == "__main__":
    main()