import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from torchvision.models.segmentation import deeplabv3_resnet50
import matplotlib.pyplot as plt
import numpy as np

# Параметры
batch_size = 8
num_epochs = 20
learning_rate = 0.001
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("Device name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")

# Датасет
class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_names = os.listdir(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir, self.image_names[idx])
        mask_path = os.path.join(self.mask_dir, self.image_names[idx])
        image = cv2.imread(image_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        mask = mask.squeeze(0)  # Убираем лишний канал
        return image, mask

# Трансформации для данных
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# Загрузка данных
train_dataset = CustomDataset("C:/Users/YaTvoyLogic/Desktop/aiproj/orig", "C:/Users/YaTvoyLogic/Desktop/aiproj/masks", transform=transform)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# Модель
model = deeplabv3_resnet50(pretrained=True)  # Предобученная модель
model.classifier[4] = nn.Conv2d(256, 1, kernel_size=1)  # Один канал на выходе
model = model.to(device)

# Оптимизатор и функция потерь
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Массивы для хранения потерь и точности
train_losses = []
train_accuracies = []

# Тренировка
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct_pixels = 0
    total_pixels = 0

    for images, masks in train_loader:
        images, masks = images.to(device), masks.to(device)  # Перенос данных на GPU
        optimizer.zero_grad()
        outputs = model(images)["out"]

        # Проверка и приведение размеров
        if outputs.shape != masks.shape:
            masks = masks.view_as(outputs)

        loss = criterion(outputs, masks.float())
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        # Считаем точность (binary accuracy)
        predicted = (torch.sigmoid(outputs) > 0.5).float()
        correct_pixels += (predicted == masks).sum().item()
        total_pixels += masks.numel()

    # Сохраняем статистику
    train_loss = running_loss / len(train_loader)
    train_losses.append(train_loss)
    train_accuracy = correct_pixels / total_pixels
    train_accuracies.append(train_accuracy)

    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {train_loss:.4f}, Accuracy: {train_accuracy:.4f}")

# Сохранение модели
torch.save(model.state_dict(), "segmentation_model.pth")
print("Model saved as 'segmentation_model.pth'.")

# Построение графиков
def plot_statistics(train_losses, train_accuracies):
    epochs = range(1, len(train_losses) + 1)

    # График потерь
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label='Training Loss')
    plt.title('Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # График точности
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accuracies, label='Training Accuracy')
    plt.title('Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.show()

# Вызов функции визуализации
plot_statistics(train_losses, train_accuracies)

# Проверка на тестовом изображении
def preprocess_image(image_path):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Преобразование в RGB
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])
    image = transform(image)
    return image.unsqueeze(0)  # Добавить размер батча

def predict_and_visualize(image_path):
    image = preprocess_image(image_path).to(device)  # Перенос изображения на GPU
    with torch.no_grad():
        output = model(image)["out"]
    predicted_mask = torch.sigmoid(output).squeeze(0).cpu().numpy()  # Преобразование выходных данных

    # Бинаризация предсказанной маски
    threshold = 0.5
    binary_mask = (predicted_mask > threshold).astype(np.uint8)

    # Оригинальное изображение
    original_image = cv2.imread(image_path)
    original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

    # Визуализация
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 3, 1)
    plt.title("Original Image")
    plt.imshow(original_image)
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Predicted Mask")
    plt.imshow(predicted_mask[0], cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Binary Mask")
    plt.imshow(binary_mask[0], cmap="gray")
    plt.axis("off")

    plt.show()

# Загрузка модели
model.load_state_dict(torch.load("segmentation_model.pth"))
model.eval()  # Переключение модели в режим оценки

# Тестирование
test_image_path = "C:/Users/YaTvoyLogic/Desktop/aiproj/test/test_image.jpg"  # Укажите путь к тестовому изображению
predict_and_visualize(test_image_path)
