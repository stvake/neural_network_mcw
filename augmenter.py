import albumentations as A
import cv2
import os
import glob

# Налаштування
input_images_path = 'dataset/train/images'  # Де лежать оригінальні фото
input_labels_path = 'dataset/train/labels'  # Де лежать оригінальні розмітки
output_images_path = 'dataset_augmented/train/images/'
output_labels_path = 'dataset_augmented/train/labels/'

# Створюємо директорії, якщо їх немає
os.makedirs(output_images_path, exist_ok=True)
os.makedirs(output_labels_path, exist_ok=True)

# Визначення 7 методів аугментації
transform = A.Compose(
    [
        A.HorizontalFlip(p=0.5),  # 1. Горизонтальне відображення
        A.RandomBrightnessContrast(p=0.5),  # 2. Зміна яскравості/контрасту
        A.Rotate(limit=15, p=0.5),  # 3. Легкий поворот
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),  # 4. Розмиття
        A.RGBShift(p=0.3),  # 5. Зсув кольорів RGB
        A.HueSaturationValue(p=0.3),  # 6. Зміна відтінку/насиченості
        A.CLAHE(p=0.3),  # 7. Адаптивне вирівнювання гістограми
    ],
    bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'])
)


def augment_data():
    image_files = glob.glob(os.path.join(input_images_path, "*.jpg"))

    print(f"Знайдено {len(image_files)} зображень для аугментації.")

    for img_path in image_files:
        # Читання зображення
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Читання лейблу
        label_path = os.path.join(
            input_labels_path,
            os.path.basename(img_path).replace(".jpg", ".txt")
        )

        if not os.path.exists(label_path):
            continue

        with open(label_path, 'r') as f:
            lines = f.readlines()

        bboxes = []
        class_labels = []

        for line in lines:
            parts = line.strip().split()
            cls = int(parts[0])
            x, y, w, h = map(float, parts[1:])
            bboxes.append([x, y, w, h])
            class_labels.append(cls)

        # Генерація 3 нових варіантів для кожного фото
        for i in range(3):
            try:
                transformed = transform(image=image, bboxes=bboxes, class_labels=class_labels)
                transformed_image = transformed['image']
                transformed_bboxes = transformed['bboxes']

                # Збереження нового фото
                filename = os.path.basename(img_path).split('.')[0]
                new_filename = f"{filename}_aug_{i}"

                cv2.imwrite(
                    os.path.join(output_images_path, new_filename + ".jpg"),
                    cv2.cvtColor(transformed_image, cv2.COLOR_RGB2BGR)
                )

                # Збереження нового лейблу
                with open(os.path.join(output_labels_path, new_filename + ".txt"), 'w') as f_out:
                    for bbox, cls in zip(transformed_bboxes, class_labels):
                        # Формат YOLO вимагає нормалізованих значень, albumentations їх зберігає
                        f_out.write(f"{cls} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")

            except Exception as e:
                print(f"Помилка при аугментації {img_path}: {e}")

    print("Аугментацію завершено.")


if __name__ == "__main__":
    augment_data()