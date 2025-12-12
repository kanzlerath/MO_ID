from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QLabel, QPushButton,
    QFileDialog, QHBoxLayout, QTextEdit, QScrollArea, QFrame
)
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt, QTimer, QEvent

import cv2
import sys
import numpy as np
import pyqtgraph as pg

from face_crowd_recognition import FaceRecognizer


class FaceThumbnail(QWidget):

    def __init__(self, index: int, pixmap: QPixmap, text: str, click_handler, parent=None):
        super().__init__(parent)
        self.index = index
        self.click_handler = click_handler

        vbox = QVBoxLayout(self)
        vbox.setContentsMargins(2, 2, 2, 2)
        vbox.setSpacing(2)

        self.img_lbl = QLabel()
        self.img_lbl.setPixmap(pixmap)
        self.img_lbl.setAlignment(Qt.AlignCenter)

        self.text_lbl = QLabel(text)
        self.text_lbl.setAlignment(Qt.AlignCenter)

        vbox.addWidget(self.img_lbl)
        vbox.addWidget(self.text_lbl)

        self.setAttribute(Qt.WA_Hover)

    def mousePressEvent(self, event):
        if callable(self.click_handler):
            self.click_handler(self.index)
        super().mousePressEvent(event)


class FaceMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face Recognition System")
        self.resize(1200, 720)

        self.setStyleSheet("""
            QMainWindow {
                background-color: #181818;
            }
            QWidget {
                color: #f5f5f5;
                font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", Arial;
                font-size: 13px;
            }
            QPushButton {
                padding: 8px 14px;
                background-color: #2c2c2c;
                border-radius: 8px;
                border: 1px solid #3a3a3a;
            }
            QPushButton:hover {
                background-color: #404040;
            }
            QPushButton:pressed {
                background-color: #505050;
            }
            QLabel#TitleLabel {
                font-size: 18px;
                font-weight: 600;
            }
            QTextEdit {
                background-color: #202020;
                border-radius: 8px;
                border: 1px solid #333333;
            }
            QFrame#PreviewFrame {
                background-color: #000000;
                border-radius: 12px;
                border: 1px solid #333333;
            }
            QScrollArea {
                background-color: transparent;
                border: none;
            }
        """)

        self.recognizer = FaceRecognizer()
        self.recognizer.load_gallery_embeddings()

        self.cap = None
        self.mode = "idle"
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        self.dist_history = []

        self.last_frame = None
        self.last_results = []
        self.selected_index = None

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(16, 12, 16, 16)
        main_layout.setSpacing(10)

        top_bar = QHBoxLayout()
        title = QLabel("Face Recognition System")
        title.setObjectName("TitleLabel")
        top_bar.addWidget(title)
        top_bar.addStretch()

        self.btn_photo = QPushButton("Фото")
        self.btn_photo.clicked.connect(self.on_photo_clicked)
        self.btn_video = QPushButton("Видео")
        self.btn_video.clicked.connect(self.on_video_clicked)
        self.btn_webcam = QPushButton("Веб-камера")
        self.btn_webcam.clicked.connect(self.on_webcam_clicked)
        self.btn_stop = QPushButton("Стоп")
        self.btn_stop.clicked.connect(self.stop_capture)

        top_bar.addWidget(self.btn_photo)
        top_bar.addWidget(self.btn_video)
        top_bar.addWidget(self.btn_webcam)
        top_bar.addWidget(self.btn_stop)

        main_layout.addLayout(top_bar)

        mid_layout = QHBoxLayout()
        mid_layout.setSpacing(14)

        preview_frame = QFrame()
        preview_frame.setObjectName("PreviewFrame")
        preview_layout = QVBoxLayout(preview_frame)
        preview_layout.setContentsMargins(8, 8, 8, 8)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(720, 480)
        preview_layout.addWidget(self.image_label)

        mid_layout.addWidget(preview_frame, stretch=3)

        right_layout = QVBoxLayout()
        right_layout.setSpacing(6)

        right_label = QLabel("Информация")
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumWidth(280)

        right_layout.addWidget(right_label)
        right_layout.addWidget(self.log, stretch=2)

        graph_label = QLabel("Минимальная дистанция по кадрам")
        self.plot = pg.PlotWidget()
        self.plot.setBackground("#202020")
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel("bottom", "Кадр")
        self.plot.setLabel("left", "min dist")
        self.curve = self.plot.plot(pen=pg.mkPen("#4CAF50", width=2))

        right_layout.addWidget(graph_label)
        right_layout.addWidget(self.plot, stretch=2)

        mid_layout.addLayout(right_layout, stretch=2)

        main_layout.addLayout(mid_layout)

        thumb_label = QLabel("Найденные лица")
        main_layout.addWidget(thumb_label)

        self.thumb_area = QScrollArea()
        self.thumb_area.setWidgetResizable(True)
        self.thumb_area.setFixedHeight(150)  # чтобы миниатюры полностью помещались

        self.thumb_container = QWidget()
        self.thumb_layout = QHBoxLayout(self.thumb_container)
        self.thumb_layout.setContentsMargins(4, 4, 4, 4)
        self.thumb_layout.setSpacing(8)
        self.thumb_area.setWidget(self.thumb_container)

        main_layout.addWidget(self.thumb_area)


    def show_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)
        pix = pix.scaled(
            self.image_label.width(),
            self.image_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.image_label.setPixmap(pix)

    def clear_thumbnails(self):
        while self.thumb_layout.count():
            item = self.thumb_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def add_thumbnails(self, frame, results):
        self.clear_thumbnails()
        self.selected_index = None

        if not results:
            return

        h, w = frame.shape[:2]

        for idx, (box, label, dist) in enumerate(results):
            x1, y1, x2, y2 = box
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(w - 1, x2); y2 = min(h - 1, y2)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            h_c, w_c = rgb.shape[:2]
            qimg = QImage(rgb.data, w_c, h_c, 3 * w_c, QImage.Format_RGB888)
            pix = QPixmap.fromImage(qimg)
            pix = pix.scaled(96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation)

            text = f"{label}\n{dist:.2f}"
            thumb = FaceThumbnail(idx, pix, text, self.on_thumbnail_clicked, parent=self.thumb_container)
            self.thumb_layout.addWidget(thumb)

        self.thumb_layout.addStretch(1)

    def log_results(self, results):
        self.log.clear()
        if not results:
            self.log.append("Лиц не найдено.")
            return

        self.log.append(f"Найдено лиц: {len(results)}\n")
        for box, label, dist in results:
            self.log.append(f"{label} — dist={dist:.4f}")

    def update_graph(self, results):
        if not results:
            return
        dists = [dist for _, _, dist in results]
        min_dist = float(np.min(dists))
        self.dist_history.append(min_dist)
        x = np.arange(len(self.dist_history))
        self.curve.setData(x, self.dist_history)

    def stop_capture(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.mode = "idle"
        self.log.append("\n[INFO] Захват остановлен.")


    def on_thumbnail_clicked(self, index: int):
        self.selected_index = index
        self.redraw_with_highlight()

    def redraw_with_highlight(self):
        if self.last_frame is None or not self.last_results:
            return

        frame = self.last_frame.copy()

        if self.selected_index is not None and 0 <= self.selected_index < len(self.last_results):
            box, label, dist = self.last_results[self.selected_index]
            x1, y1, x2, y2 = box
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(frame.shape[1] - 1, x2)
            y2 = min(frame.shape[0] - 1, y2)

            color = (255, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)

        self.show_frame(frame)


    def on_photo_clicked(self):
        self.stop_capture()
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать изображение", "", "Images (*.jpg *.png *.jpeg)"
        )
        if not path:
            return

        img = cv2.imread(path)
        if img is None:
            self.log.append(f"[ERROR] Не удалось прочитать файл: {path}")
            return

        img_out, results = self.recognizer.recognize_faces_in_image(img, draw_labels=False)
        self.last_frame = img_out.copy()
        self.last_results = results

        self.show_frame(img_out)
        self.log_results(results)
        self.add_thumbnails(img_out, results)
        self.dist_history.clear()
        self.update_graph(results)

    def on_video_clicked(self):
        self.stop_capture()
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать видео", "", "Video (*.mp4 *.avi *.mov *.mkv)"
        )
        if not path:
            return

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            self.log.append(f"[ERROR] Не удалось открыть видео: {path}")
            return

        self.cap = cap
        self.mode = "video"
        self.dist_history.clear()
        self.last_frame = None
        self.last_results = []
        self.selected_index = None

        self.log.append(f"[INFO] Запущено видео: {path}")
        self.timer.start(30)

    def on_webcam_clicked(self):
        self.stop_capture()
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.log.append("[ERROR] Не удалось открыть веб-камеру.")
            return

        self.cap = cap
        self.mode = "webcam"
        self.dist_history.clear()
        self.last_frame = None
        self.last_results = []
        self.selected_index = None

        self.log.append("[INFO] Веб-камера запущена. Нажмите 'Стоп' для остановки.")
        self.timer.start(30)


    def update_frame(self):
        if self.cap is None:
            self.timer.stop()
            return

        ret, frame = self.cap.read()
        if not ret:
            self.log.append("[INFO] Видео закончено.")
            self.stop_capture()
            return

        img_out, results = self.recognizer.recognize_faces_in_image(frame, draw_labels=False)
        self.last_frame = img_out.copy()
        self.last_results = results

        if self.selected_index is not None:
            self.redraw_with_highlight()
        else:
            self.show_frame(img_out)

        self.log_results(results)
        self.add_thumbnails(img_out, results)
        self.update_graph(results)


    def closeEvent(self, event):
        self.stop_capture()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = FaceMainWindow()
    win.show()
    sys.exit(app.exec())