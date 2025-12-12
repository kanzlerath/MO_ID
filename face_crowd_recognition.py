import os
import glob
import argparse
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1


GALLERY_DIR = "data/gallery"
EMBEDDINGS_PATH = "face_gallery.npz"

# порог: если расстояние больше — считаем лицо неизвестным
THRESHOLD = 0.9

# размер кадра при обработке видео/вебки (для скорости)
FRAME_WIDTH = 960


def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    num = np.dot(a, b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 1.0
    cos_sim = num / denom
    return 1.0 - cos_sim


class FaceRecognizer:
    def __init__(self,
                 gallery_dir: str = GALLERY_DIR,
                 embeddings_path: str = EMBEDDINGS_PATH,
                 threshold: float = THRESHOLD):
        self.gallery_dir = gallery_dir
        self.embeddings_path = embeddings_path
        self.threshold = threshold

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Using device: {self.device}")

        self.mtcnn = MTCNN(image_size=160,
                           margin=20,
                           min_face_size=20,
                           keep_all=True,
                           device=self.device)

        self.embedder = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

        self.gallery_embeddings: Optional[np.ndarray] = None
        self.gallery_labels: List[str] = []


    def build_gallery_embeddings(self):

        persons = sorted(
            [d for d in os.listdir(self.gallery_dir)
             if os.path.isdir(os.path.join(self.gallery_dir, d))]
        )

        if not persons:
            print(f"[WARN] В каталоге '{self.gallery_dir}' не найдено ни одной папки с людьми.")
            return

        all_embeddings = []
        all_labels = []

        for person in persons:
            person_dir = os.path.join(self.gallery_dir, person)
            image_paths = glob.glob(os.path.join(person_dir, "*.jpg")) + \
                          glob.glob(os.path.join(person_dir, "*.png")) + \
                          glob.glob(os.path.join(person_dir, "*.jpeg"))

            if not image_paths:
                print(f"[WARN] Для '{person}' не найдено изображений, пропускаем.")
                continue

            print(f"[INFO] Обработка галереи для: {person} ({len(image_paths)} изображений)")
            face_tensors = []

            for img_path in image_paths:
                img = cv2.imread(img_path)
                if img is None:
                    print(f"[WARN] Не удалось прочитать {img_path}, пропуск.")
                    continue

                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                with torch.no_grad():
                    # MTCNN вернёт список тензоров лиц (или None)
                    faces = self.mtcnn(img_rgb)
                if faces is None:
                    print(f"[WARN] На {img_path} лицо не найдено.")
                    continue

                if isinstance(faces, torch.Tensor):
                    if faces.ndim == 3:
                        faces = faces.unsqueeze(0)
                for f in faces:
                    face_tensors.append(f)

            if not face_tensors:
                print(f"[WARN] У '{person}' нет валидных лиц, пропуск.")
                continue

            face_stack = torch.stack(face_tensors).to(self.device)

            with torch.no_grad():
                embeddings = self.embedder(face_stack).cpu().numpy()

            mean_embedding = np.mean(embeddings, axis=0)
            all_embeddings.append(mean_embedding)
            all_labels.append(person)

        if not all_embeddings:
            print("[ERROR] Не удалось сформировать эмбеддинги галереи.")
            return

        all_embeddings = np.stack(all_embeddings, axis=0)
        np.savez(self.embeddings_path,
                 embeddings=all_embeddings,
                 labels=np.array(all_labels))

        self.gallery_embeddings = all_embeddings
        self.gallery_labels = list(all_labels)

        print(f"[INFO] Готово. Сохранено {len(self.gallery_labels)} лиц в {self.embeddings_path}")

    def load_gallery_embeddings(self):
        if not os.path.exists(self.embeddings_path):
            print(f"[WARN] Файл {self.embeddings_path} не найден. Сначала выполните build-gallery.")
            return

        data = np.load(self.embeddings_path, allow_pickle=True)
        self.gallery_embeddings = data["embeddings"]
        self.gallery_labels = list(data["labels"])
        print(f"[INFO] Загружено {len(self.gallery_labels)} лиц из галереи.")


    def embed_faces(self, face_crops: List[np.ndarray]) -> Optional[np.ndarray]:

        if not face_crops:
            return None

        tensors = []
        for crop in face_crops:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(rgb, (160, 160))
            t = torch.tensor(img_resized / 255.0, dtype=torch.float32).permute(2, 0, 1)
            tensors.append(t)

        batch = torch.stack(tensors).to(self.device)

        with torch.no_grad():
            emb = self.embedder(batch).cpu().numpy()
        return emb

    def match_embedding(self, embedding: np.ndarray) -> Tuple[str, float]:
        if self.gallery_embeddings is None or len(self.gallery_labels) == 0:
            return "unknown", 1.0

        dists = [cosine_distance(embedding, g) for g in self.gallery_embeddings]
        idx = int(np.argmin(dists))
        best_dist = dists[idx]
        label = self.gallery_labels[idx]

        if best_dist > self.threshold:
            return "unknown", best_dist
        else:
            return label, best_dist

    def recognize_faces_in_image(self, img_bgr: np.ndarray, draw_labels: bool = True):

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_bgr.shape[:2]

        with torch.no_grad():
            boxes, probs = self.mtcnn.detect(img_rgb)

        if boxes is None:
            return img_bgr.copy(), []

        boxes = boxes.astype(int)
        results = []
        face_crops = []

        for box in boxes:
            x1, y1, x2, y2 = box
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w - 1, x2)
            y2 = min(h - 1, y2)
            crop = img_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                face_crops.append(None)
            else:
                face_crops.append(crop)

        # эмбеддинги
        valid_indices = []
        valid_crops = []
        for idx, crop in enumerate(face_crops):
            if crop is None or crop.size == 0:
                continue
            valid_indices.append(idx)
            valid_crops.append(crop)

        if not valid_crops:
            return img_bgr.copy(), []

        embeddings = self.embed_faces(valid_crops)

        # сопоставление
        for emb_idx, face_idx in enumerate(valid_indices):
            emb = embeddings[emb_idx]
            label, dist = self.match_embedding(emb)
            box = boxes[face_idx]
            results.append((box, label, dist))

        # рисуем рамки
        img_out = img_bgr.copy()
        for box, label, dist in results:
            x1, y1, x2, y2 = box
            color = (0, 255, 0) if label != "unknown" else (0, 0, 255)
            cv2.rectangle(img_out, (x1, y1), (x2, y2), color, 2)

            if draw_labels:
                text = f"{label} ({dist:.2f})"
                cv2.putText(
                    img_out,
                    text,
                    (x1, max(0, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        return img_out, results

def cmd_build_gallery(args):
    recognizer = FaceRecognizer()
    recognizer.build_gallery_embeddings()


def cmd_image(args):
    recognizer = FaceRecognizer()
    recognizer.load_gallery_embeddings()

    if recognizer.gallery_embeddings is None:
        print("[ERROR] Галерея не загружена. Сначала выполните build-gallery.")
        return

    if not os.path.exists(args.path):
        print(f"[ERROR] Файл '{args.path}' не найден.")
        return

    img = cv2.imread(args.path)
    if img is None:
        print(f"[ERROR] Не удалось прочитать '{args.path}'.")
        return

    img_out, results = recognizer.recognize_faces_in_image(img)

    print("[INFO] Найдены лица:")
    for box, label, dist in results:
        print(f"  - {label}, dist={dist:.3f}, bbox={box}")

    cv2.imshow("Faces", img_out)
    print("[INFO] Нажмите любую клавишу, чтобы закрыть окно.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if args.save:
        ensure_dir(os.path.dirname(args.save) or ".")
        cv2.imwrite(args.save, img_out)
        print(f"[INFO] Результат сохранён в {args.save}")


def cmd_video(args):
    recognizer = FaceRecognizer()
    recognizer.load_gallery_embeddings()

    if recognizer.gallery_embeddings is None:
        print("[ERROR] Галерея не загружена. Сначала выполните build-gallery.")
        return

    if not os.path.exists(args.path):
        print(f"[ERROR] Файл '{args.path}' не найден.")
        return

    cap = cv2.VideoCapture(args.path)
    if not cap.isOpened():
        print(f"[ERROR] Не удалось открыть видео '{args.path}'.")
        return

    print("[INFO] Нажмите 'q' для выхода.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        scale = FRAME_WIDTH / float(w)
        frame_resized = cv2.resize(frame, (int(w * scale), int(h * scale)))

        img_out, results = recognizer.recognize_faces_in_image(frame_resized)

        cv2.imshow("Video", img_out)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def cmd_webcam(args):
    recognizer = FaceRecognizer()
    recognizer.load_gallery_embeddings()

    if recognizer.gallery_embeddings is None:
        print("[ERROR] Галерея не загружена. Сначала выполните build-gallery.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Не удалось открыть веб-камеру.")
        return

    print("[INFO] Нажмите 'q' для выхода.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        scale = FRAME_WIDTH / float(w)
        frame_resized = cv2.resize(frame, (int(w * scale), int(h * scale)))

        img_out, results = recognizer.recognize_faces_in_image(frame_resized)

        cv2.imshow("Webcam", img_out)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()



def parse_args():
    parser = argparse.ArgumentParser(
        description="Система детекции и распознавания лиц в многолюдных сценах"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_build = subparsers.add_parser(
        "build-gallery",
        help="Построить эмбеддинги для галереи лиц"
    )
    p_build.set_defaults(func=cmd_build_gallery)

    p_image = subparsers.add_parser(
        "image",
        help="Распознать лица на одном изображении"
    )
    p_image.add_argument(
        "--path", "-p",
        type=str,
        required=True,
        help="Путь к изображению"
    )
    p_image.add_argument(
        "--save", "-s",
        type=str,
        default=None,
        help="Путь для сохранения результата (опционально)"
    )
    p_image.set_defaults(func=cmd_image)

    p_video = subparsers.add_parser(
        "video",
        help="Распознать лица на видео"
    )
    p_video.add_argument(
        "--path", "-p",
        type=str,
        required=True,
        help="Путь к видеофайлу"
    )
    p_video.set_defaults(func=cmd_video)

    p_webcam = subparsers.add_parser(
        "webcam",
        help="Распознавание лиц в режиме веб-камеры"
    )
    p_webcam.set_defaults(func=cmd_webcam)

    return parser.parse_args()


def main():
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()