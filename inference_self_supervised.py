import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from model.WPFormer import WPFormer

# ====================== 配置 ======================
CLASS_NAMES = {
    "darkpit": 0,
    "spot": 1,
    "scratch": 2,
}
CLASS_INDEX_TO_NAME = {v: k for k, v in CLASS_NAMES.items()}
NUM_CLASSES = len(CLASS_NAMES)
TRAIN_SIZE = 384
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 图像预处理
TRANSFORM = transforms.Compose([
    transforms.Resize((TRAIN_SIZE, TRAIN_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 逆归一化（用于显示重构图像）
inv_normalize = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_model(model_path):
    print(f"Loading model from {model_path}...")
    model = WPFormer(method="pvt_v2_b2", channel=64, num_classes=NUM_CLASSES)
    checkpoint = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()
    print("Model loaded successfully!")
    return model

def predict_single_image(model, image_path):
    original_image = Image.open(image_path).convert("RGB")
    input_tensor = TRANSFORM(original_image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        
        # 分类结果
        pred_logits = outputs["pred_logits"]
        class_probs = F.softmax(pred_logits, dim=1).squeeze().cpu().numpy()
        pred_class_idx = np.argmax(class_probs)
        pred_class_name = CLASS_INDEX_TO_NAME[pred_class_idx]
        pred_score = class_probs[pred_class_idx]
        
        # 重构图像
        reconstructed = outputs["reconstructed"].squeeze().cpu()
        reconstructed = reconstructed.permute(1, 2, 0).numpy()
        reconstructed = np.clip(reconstructed, 0, 1)
        
        # 原始图像（逆归一化用于显示）
        img_orig = inv_normalize(input_tensor.squeeze().cpu())
        img_orig = torch.clamp(img_orig, 0, 1)
        img_orig = img_orig.permute(1, 2, 0).numpy()
    
    return {
        "class_name": pred_class_name,
        "class_idx": pred_class_idx,
        "score": pred_score,
        "all_probs": class_probs,
        "reconstructed": reconstructed,
        "original_image": original_image,
        "img_orig_normalized": img_orig
    }

def visualize_results(result, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 原始图像
    axes[0, 0].imshow(result["original_image"])
    axes[0, 0].set_title('原始图像', fontsize=14)
    axes[0, 0].axis('off')
    
    # 重构图像
    axes[0, 1].imshow(result["reconstructed"])
    axes[0, 1].set_title('自监督重构图像', fontsize=14)
    axes[0, 1].axis('off')
    
    # 重构误差
    recon_error = np.abs(result["img_orig_normalized"] - result["reconstructed"]).mean(axis=2)
    im = axes[1, 0].imshow(recon_error, cmap='jet')
    axes[1, 0].set_title('重构误差热力图', fontsize=14)
    axes[1, 0].axis('off')
    plt.colorbar(im, ax=axes[1, 0])
    
    # 分类结果
    class_names_list = [CLASS_INDEX_TO_NAME[i] for i in range(NUM_CLASSES)]
    bars = axes[1, 1].barh(class_names_list, result["all_probs"], color='steelblue')
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_title(
        f'分类结果: {result["class_name"]}\n置信度: {result["score"]:.4f}', 
        fontsize=14
    )
    
    for bar, prob in zip(bars, result["all_probs"]):
        width = bar.get_width()
        axes[1, 1].text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                        f'{prob:.2f}', ha='left', va='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Result saved to: {save_path}")
    
    plt.show()

def main():
    model_path = "./save/best_model_selfsup.pth"
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please train the model first!")
        return
    
    model = load_model(model_path)
    
    while True:
        print("\n" + "="*50)
        print("请选择模式:")
        print("1. 预测单张图像（带可视化）")
        print("2. 批量预测整个文件夹")
        print("3. 退出")
        
        choice = input("请输入选择 (1/2/3): ").strip()
        
        if choice == "1":
            image_path = input("请输入图像路径: ").strip()
            if os.path.exists(image_path):
                result = predict_single_image(model, image_path)
                
                print(f"\n检测结果:")
                print(f"图像: {os.path.basename(image_path)}")
                print(f"预测类别: {result['class_name']}")
                print(f"置信度: {result['score']:.4f}")
                print("\n所有类别概率:")
                for i, prob in enumerate(result['all_probs']):
                    print(f"  {CLASS_INDEX_TO_NAME[i]}: {prob:.4f}")
                
                # 可视化
                save_path = os.path.join("./results", f"{os.path.splitext(os.path.basename(image_path))[0]}_result.png")
                os.makedirs("./results", exist_ok=True)
                visualize_results(result, save_path)
            else:
                print("图像文件不存在！")
        
        elif choice == "2":
            folder_path = input("请输入文件夹路径: ").strip()
            if os.path.isdir(folder_path):
                image_extensions = ('.png', '.jpg', '.jpeg', '.bmp')
                image_files = []
                for root, dirs, files in os.walk(folder_path):
                    for file in files:
                        if file.lower().endswith(image_extensions):
                            image_files.append(os.path.join(root, file))
                
                print(f"找到 {len(image_files)} 张图像")
                
                results = []
                correct = 0
                total = 0
                
                for img_path in image_files:
                    result = predict_single_image(model, img_path)
                    results.append({
                        "path": img_path,
                        "pred_class": result['class_name'],
                        "score": result['score']
                    })
                    
                    # 尝试从路径获取真实标签
                    parent_folder = os.path.basename(os.path.dirname(img_path))
                    if parent_folder in CLASS_NAMES:
                        total += 1
                        if result['class_name'] == parent_folder:
                            correct += 1
                    
                    print(f"[{len(results)}/{len(image_files)}] "
                          f"{os.path.basename(img_path)} -> {result['class_name']} ({result['score']:.2f})")
                
                print("\n" + "="*50)
                print("批量预测完成！")
                if total > 0:
                    acc = 100 * correct / total
                    print(f"在有标签的 {total} 张图像上，准确率: {acc:.2f}%")
                
                from collections import Counter
                class_counts = Counter([r['pred_class'] for r in results])
                print("\n各类别预测数量:")
                for class_name, count in class_counts.items():
                    print(f"  {class_name}: {count}")
                
            else:
                print("文件夹不存在！")
        
        elif choice == "3":
            print("再见！")
            break
        
        else:
            print("无效选择，请重新输入")

if __name__ == "__main__":
    main()