import os
import torch
import numpy as np
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from dataset import get_dataloaders
from model import ChestXRayModel
from train import train_model
from explain import generate_gradcam, evaluate_insertion_deletion, evaluate_aopc, evaluate_semantic_consistency

def download_dataset(url, output_dir):
    print("Downloading dataset...")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        try:
            gdown.download_folder(url, output=output_dir, quiet=False, use_cookies=False)
        except Exception as e:
            print(f"Failed to download from folder link: {e}")
            print("Please ensure you have access to the link or download manually.")
    else:
        print("Dataset directory already exists. Skipping download.")

def plot_and_save_heatmap(image_tensor, heatmap, save_path, title="Explainability Map"):
    import matplotlib.pyplot as plt
    
    # Normalize image tensor for display
    img = image_tensor.squeeze().cpu().numpy().transpose(1, 2, 0)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = std * img + mean
    img = np.clip(img, 0, 1)
    
    # Ensure heatmap is 2D
    if len(heatmap.shape) == 3:
        heatmap = heatmap.squeeze(0)
        
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title('Original')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(img)
    plt.imshow(heatmap, cmap='jet', alpha=0.5) # Overlay
    plt.title(title)
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def main():
    
    dataset_url = "https://drive.google.com/drive/folders/17uZ2VY-ZG-QLchKkdLSbyQkvBjXjGvPU"
    data_dir = "./dataset"
    output_dir = "./output"
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Ensure dataset exists
    if not os.path.exists(data_dir) or len(os.listdir(data_dir)) == 0:
        print("Dataset directory is empty.")
        print("Please manually download the dataset from the Google Drive link and place it in the 'dataset' directory.")
        return
    
    # 2. Get dataloaders
    train_loader, val_loader = get_dataloaders(data_dir, batch_size=16, img_size=224)
    
    if train_loader is None:
        print("No data found. Exiting.")
        return
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 3. Model setup
    print("Setting up ViT model...")
    model = ChestXRayModel(model_name='vit_base_patch16_224', num_classes=3, pretrained=True)
    
    # 4. Train Model
    model_path = os.path.join(output_dir, "vit_xray.pth")
    if os.path.exists(model_path):
        print("Found saved model weights! Loading them instead of retraining...")
        model.load_state_dict(torch.load(model_path, map_location=device))
        history = {'train_loss': [], 'val_loss': []} # Empty history since we didn't train
    else:
        print("Starting training...")
        model, history = train_model(model, train_loader, val_loader, epochs=5, learning_rate=1e-4, device=device)
        # Save model
        torch.save(model.state_dict(), model_path)
    
    # 5. Explainability Analysis
    print("Starting Explainability Analysis...")
    model.eval()
    
    # Get a sample batch from validation
    sample_inputs, sample_labels = next(iter(val_loader))
    sample_input = sample_inputs[0:1].to(device)
    target_class = sample_labels[0].item()
    
    from explain import generate_integrated_gradients, generate_attention_rollout, calculate_entropy
    
    # Generate Attention Rollout
    print("Generating Attention Rollout...")
    heatmap_rollout = generate_attention_rollout(model, sample_input)
    plot_and_save_heatmap(sample_inputs[0:1], heatmap_rollout, os.path.join(output_dir, "attention_rollout_sample.png"), title="Attention Rollout")
    
    # Generate Integrated Gradients
    print("Generating Integrated Gradients...")
    heatmap_ig = generate_integrated_gradients(model, sample_input, target_class)
    plot_and_save_heatmap(sample_inputs[0:1], heatmap_ig, os.path.join(output_dir, "integrated_gradients_sample.png"), title="Integrated Gradients")
    
    # Evaluate and Compare Methods
    methods = {"Attention Rollout": heatmap_rollout, "Integrated Gradients": heatmap_ig}
    
    for name, heatmap in methods.items():
        print(f"\n--- Evaluating {name} ---")
        ins_auc, del_auc, ins_scores, del_scores = evaluate_insertion_deletion(
            model, sample_input, target_class, heatmap, steps=10, device=device
        )
        aopc_score = evaluate_aopc(del_scores)
        entropy_score = calculate_entropy(heatmap)
        
        print(f"Metrics: Insertion AUC: {ins_auc:.4f}, Deletion AUC: {del_auc:.4f}, AOPC: {aopc_score:.4f}, Entropy: {entropy_score:.4f}")
    
    # Bonus Task Evaluation (on Attention Rollout as baseline)
    print("\nRunning Bonus Evaluation Metric (Semantic Consistency on Attention Rollout)...")
    consistency_score, noisy_heatmap = evaluate_semantic_consistency(
        model, sample_input, target_class, 
        lambda m, i, t: generate_attention_rollout(m, i), 
        heatmap_rollout, device=device
    )
    
    print(f"Bonus Metric - Semantic Consistency Score: {consistency_score:.4f}")
    
    # Plot performance metrics over epochs
    plt.figure()
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.legend()
    plt.savefig(os.path.join(output_dir, "loss_plot.png"))
    plt.close()

if __name__ == "__main__":
    main()
