import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.optim as optim
import os
from PIL import Image
from torch.optim.lr_scheduler import CosineAnnealingLR
from model.WPFormer import WPFormer
import torch.nn.functional as F
import warnings
warnings.filterwarnings("ignore", message="Overwriting pvt_v2_b0 in registry")
warnings.filterwarnings("ignore", message="Overwriting pvt_v2_b1 in registry")
warnings.filterwarnings("ignore", message="Overwriting pvt_v2_b2 in registry")
warnings.filterwarnings("ignore", message="Overwriting pvt_v2_b3 in registry")
warnings.filterwarnings("ignore", message="Overwriting pvt_v2_b4 in registry")
warnings.filterwarnings("ignore", message="Overwriting pvt_v2_b5 in registry")
# 解决OpenMP库冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# ====================== 配置参数 ======================
CLASS_NAMES = {
    "darkpit": 0,   # 凹坑
    "spot": 1,      # 亮点
    "scratch": 2,   # 划痕
}
NUM_CLASSES = len(CLASS_NAMES)
CLASS_INDEX_TO_NAME = {v: k for k, v in CLASS_NAMES.items()}

EPOCHS = 100
BATCH_SIZE = 8
LEARNING_RATE = 8e-5
TRAIN_SIZE = 384
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 损失权重
LAMBDA_RECON = 1.0    # 自监督重构损失权重
LAMBDA_CLASS = 1.0    # 分类损失权重

DATA_ROOT = "./Dataset/"
TRAIN_DIR = os.path.join(DATA_ROOT, "train/image/")
VAL_DIR = os.path.join(DATA_ROOT, "test/image/")

# ====================== 数据增强（自监督专用） ======================
train_transform = transforms.Compose([
    transforms.Resize((TRAIN_SIZE, TRAIN_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((TRAIN_SIZE, TRAIN_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 用于重构损失的逆归一化（可视化用）
inv_normalize = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)

# ====================== 联合损失函数 ======================
class SelfSupClassLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.recon_loss = nn.MSELoss()
        self.class_loss = nn.CrossEntropyLoss()

    def forward(self, outputs, targets):
        """
        outputs: {"pred_masks", "pred_logits", "reconstructed"}
        targets: {"image_original", "label"}
        """
        # 1. 自监督重构损失
        # 将输入图像逆归一化到[0,1]作为重构目标
        img_orig = inv_normalize(targets["image_original"])
        img_orig = torch.clamp(img_orig, 0, 1)
        loss_recon = self.recon_loss(outputs["reconstructed"], img_orig)
        
        # 2. 分类损失
        loss_class = self.class_loss(outputs["pred_logits"], targets["label"])
        
        # 3. 总损失
        total_loss = LAMBDA_RECON * loss_recon + LAMBDA_CLASS * loss_class
        
        return total_loss, {
            "loss_recon": loss_recon.item(),
            "loss_class": loss_class.item()
        }

# ====================== 数据集定义 ======================
class FolderDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        self.samples = []
        for class_name in os.listdir(root_dir):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir) and class_name in CLASS_NAMES:
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        self.samples.append({
                            "image_path": os.path.join(class_dir, img_name),
                            "class_name": class_name,
                            "label": CLASS_NAMES[class_name]
                        })
        
        print(f"Loaded {len(self.samples)} samples from {root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["image_path"]).convert("RGB")
        label = torch.tensor(sample["label"], dtype=torch.long)
        
        if self.transform:
            image = self.transform(image)
        
        return {
            "image": image,
            "label": label,
            "image_path": sample["image_path"]
        }

# ====================== 主训练函数 ======================
def train():
    # 创建数据集
    train_dataset = FolderDataset(TRAIN_DIR, transform=train_transform)
    val_dataset = FolderDataset(VAL_DIR, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    # 创建模型
    print(f"Creating model with {NUM_CLASSES} classes...")
    model = WPFormer(method="pvt_v2_b2", channel=64, num_classes=NUM_CLASSES)
    if torch.cuda.is_available():
        model = model.cuda()
    
    # 优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-7)
    criterion = SelfSupClassLoss()
    
    # 训练循环
    print("--- Start Self-Supervised + Classification Training ---")
    best_val_acc = 0.0
    
    for epoch in range(EPOCHS):
        # 训练
        model.train()
        epoch_loss = 0.0
        epoch_recon_loss = 0.0
        epoch_class_loss = 0.0
        
        for i, batch in enumerate(train_loader):
            images = batch["image"].to(DEVICE)
            labels = batch["label"].to(DEVICE)
            
            optimizer.zero_grad()
            
            # 前向传播
            outputs = model(images)
            
            # 计算损失
            targets = {
                "image_original": images,  # 用于重构损失
                "label": labels
            }
            total_loss, loss_dict = criterion(outputs, targets)
            
            # 反向传播
            total_loss.backward()
            optimizer.step()
            
            # 记录
            epoch_loss += total_loss.item()
            epoch_recon_loss += loss_dict["loss_recon"]
            epoch_class_loss += loss_dict["loss_class"]
            
            if i % 10 == 9:
                print(f'Epoch {epoch}, Batch {i+1}, '
                      f'Total: {total_loss.item():.4f}, '
                      f'Recon: {loss_dict["loss_recon"]:.4f}, '
                      f'Class: {loss_dict["loss_class"]:.4f}')
        
        # 验证
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(DEVICE)
                labels = batch["label"].to(DEVICE)
                
                outputs = model(images)
                pred_logits = outputs["pred_logits"]
                _, predicted = torch.max(pred_logits.data, 1)
                
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_acc = 100 * correct / total
        avg_loss = epoch_loss / len(train_loader)
        avg_recon = epoch_recon_loss / len(train_loader)
        avg_class = epoch_class_loss / len(train_loader)
        
        print(f'\nEpoch {epoch} completed.')
        print(f'Avg Total: {avg_loss:.4f}, '
              f'Avg Recon: {avg_recon:.4f}, '
              f'Avg Class: {avg_class:.4f}, '
              f'Val Acc: {val_acc:.2f}%')
        
        lr_scheduler.step()
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join("./save", "best_model_selfsup.pth")
            os.makedirs("./save", exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"Best model saved with acc: {best_val_acc:.2f}%")
        
        # 定期保存
        if (epoch + 1) % 10 == 0:
            save_path = os.path.join("./save", f"model_selfsup_epoch{epoch+1}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Model saved at epoch {epoch+1}")

if __name__ == '__main__':
    train()