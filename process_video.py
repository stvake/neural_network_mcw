import os

from ultralytics import YOLO


def process_video():
    # Завантаження навченої моделі
    model = YOLO('runs/detect/yolo_model/weights/best.pt')

    # Шлях до вхідного відео
    videos_path = 'videos'

    # Обробка та збереження
    for video in os.listdir(videos_path):
        results = model.predict(source=f"{videos_path}/{video}", save=True, conf=0.5)

    print(f"Відео оброблено. Результат збережено в папці runs/detect/predict...")


if __name__ == "__main__":
    process_video()