from ultralytics import YOLO


def train_model():
    # Завантаження моделі. 'yolo11n.pt' - це найновіша nano версія (швидка)
    model = YOLO('yolo11n.pt')

    # Навчання моделі
    results = model.train(
        data='dataset_augmented/data.yaml',  # шлях до yaml файлу
        epochs=50,  # кількість епох
        imgsz=640,  # розмір зображення
        batch=16,
        name='yolo_model'  # назва директорії результатів
    )

    print("Навчання завершено!")

    # Експорт моделі
    success = model.export(format='onnx')


if __name__ == "__main__":
    train_model()
