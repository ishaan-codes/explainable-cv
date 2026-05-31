import torch
import torch.nn.functional as F
import numpy as np
import cv2
from captum.attr import LayerGradCam
from scipy.stats import entropy
import matplotlib.pyplot as plt

def generate_gradcam(model, input_tensor, target_class, layer):
    """
    Generate Grad-CAM heatmap using Captum.
    """
    model.eval()
    gradcam = LayerGradCam(model, layer)
    # attribute returns a tensor of shape (batch, 1, H, W)
    attribution = gradcam.attribute(input_tensor, target=target_class)
    
    # Upsample to match input size
    attribution = F.interpolate(attribution, size=input_tensor.shape[2:], mode='bilinear', align_corners=False)
    
    attribution = attribution.squeeze().cpu().detach().numpy()
    
    # Normalize
    attribution = np.maximum(attribution, 0)
    if attribution.max() > 0:
        attribution /= attribution.max()
        
    return attribution

from captum.attr import IntegratedGradients

def generate_integrated_gradients(model, input_tensor, target_class):
    """
    Generate Integrated Gradients heatmap using Captum.
    """
    model.eval()
    ig = IntegratedGradients(model)
    
    # Calculate attribution
    attribution, delta = ig.attribute(input_tensor, target=target_class, return_convergence_delta=True)
    
    # Sum over color channels to get a 2D heatmap
    attribution = attribution.squeeze().cpu().detach().numpy()
    attribution = np.sum(np.abs(attribution), axis=0)
    
    # Normalize
    attribution = np.maximum(attribution, 0)
    if attribution.max() > 0:
        attribution /= attribution.max()
        
    return attribution

def generate_attention_rollout(model, input_tensor, discard_ratio=0.9):
    """
    Generate Attention Rollout heatmap for Vision Transformer.
    Works by registering forward hooks on the attention layers of a timm ViT.
    """
    attentions = []
    
    def hook(module, input, output):
        attentions.append(output.detach().cpu())
        
    hooks = []
    # Hook into the attention dropout layer to get the attention probability matrix
    for block in model.model.blocks:
        # Disable fused_attn to force timm to compute explicit attention matrix
        if hasattr(block.attn, 'fused_attn'):
            block.attn.fused_attn = False
        hooks.append(block.attn.attn_drop.register_forward_hook(hook))
        
    model.eval()
    with torch.no_grad():
        _ = model(input_tensor)
        
    for h in hooks:
        h.remove()
        
    # Identity matrix for residual connections
    result = torch.eye(attentions[0].size(-1))
    
    for attention in attentions:
        attention = attention.squeeze(0) # (num_heads, seq, seq)
        # Average attention across all heads
        attention_heads_fused = attention.mean(axis=0)
        
        # Add residual connection
        attention_heads_fused += torch.eye(attention_heads_fused.size(0))
        
        # Normalize rows to sum to 1
        attention_heads_fused = attention_heads_fused / attention_heads_fused.sum(dim=-1).unsqueeze(-1)
        
        result = torch.matmul(attention_heads_fused, result)
        
    # Extract the attention from the CLS token (index 0) to all other spatial patches
    mask = result[0, 1:] 
    
    # Optionally discard lowest attention weights to reduce noise
    flat = mask.flatten()
    sorted_idx = torch.argsort(flat)
    discard_idx = int(len(flat) * discard_ratio)
    mask[sorted_idx[:discard_idx]] = 0
    
    # Reshape the 196 patches into a 14x14 grid
    grid_size = int(np.sqrt(mask.size(0)))
    mask = mask.reshape(grid_size, grid_size).numpy()
    
    # Normalize to [0, 1]
    if mask.max() > 0:
        mask = mask / mask.max()
        
    # Upsample to match original image size
    heatmap = cv2.resize(mask, (input_tensor.shape[-1], input_tensor.shape[-2]))
    return heatmap

def calculate_entropy(heatmap):
    """
    Calculate entropy of the normalized saliency map.
    Lower entropy means the map is more focused (sharper).
    """
    # Flatten and normalize to sum to 1 (like a probability distribution)
    p = heatmap.flatten()
    p = p / (p.sum() + 1e-8)
    return entropy(p)

def apply_perturbation(image_tensor, heatmap, steps=10, mode='deletion'):
    """
    Iteratively perturb image based on heatmap importance.
    mode: 'deletion' (remove top pixels) or 'insertion' (add top pixels to blank image)
    """
    B, C, H, W = image_tensor.shape
    flattened_heatmap = heatmap.flatten()
    
    # Get sorted indices (descending order of importance)
    sorted_indices = np.argsort(flattened_heatmap)[::-1]
    
    pixels_per_step = len(sorted_indices) // steps
    
    perturbed_images = []
    
    if mode == 'deletion':
        current_image = image_tensor.clone().cpu().numpy().squeeze()
        for i in range(steps + 1):
            if i > 0:
                # Set next batch of important pixels to 0 (or mean color)
                start_idx = (i-1) * pixels_per_step
                end_idx = i * pixels_per_step if i < steps else len(sorted_indices)
                idxs_to_remove = sorted_indices[start_idx:end_idx]
                
                # Convert 1D indices back to 2D
                y_idxs = idxs_to_remove // W
                x_idxs = idxs_to_remove % W
                
                current_image[:, y_idxs, x_idxs] = 0 # Masking with black
                
            img_tensor = torch.tensor(current_image).unsqueeze(0)
            perturbed_images.append(img_tensor)
            
    elif mode == 'insertion':
        current_image = np.zeros_like(image_tensor.cpu().numpy().squeeze())
        for i in range(steps + 1):
            if i > 0:
                # Add next batch of important pixels from original image
                start_idx = (i-1) * pixels_per_step
                end_idx = i * pixels_per_step if i < steps else len(sorted_indices)
                idxs_to_add = sorted_indices[start_idx:end_idx]
                
                y_idxs = idxs_to_add // W
                x_idxs = idxs_to_add % W
                
                orig_img = image_tensor.cpu().numpy().squeeze()
                current_image[:, y_idxs, x_idxs] = orig_img[:, y_idxs, x_idxs]
                
            img_tensor = torch.tensor(current_image).unsqueeze(0)
            perturbed_images.append(img_tensor)
            
    return perturbed_images

def evaluate_insertion_deletion(model, image_tensor, target_class, heatmap, steps=10, device='cpu'):
    """
    Calculate Insertion and Deletion scores.
    """
    model.to(device)
    model.eval()
    
    del_images = apply_perturbation(image_tensor, heatmap, steps=steps, mode='deletion')
    ins_images = apply_perturbation(image_tensor, heatmap, steps=steps, mode='insertion')
    
    del_scores = []
    ins_scores = []
    
    with torch.no_grad():
        for d_img, i_img in zip(del_images, ins_images):
            d_img = d_img.to(device)
            i_img = i_img.to(device)
            
            d_out = F.softmax(model(d_img), dim=1)[0, target_class].item()
            i_out = F.softmax(model(i_img), dim=1)[0, target_class].item()
            
            del_scores.append(d_out)
            ins_scores.append(i_out)
            
    # AUC for insertion and deletion
    del_auc = np.trapezoid(del_scores, dx=1.0/steps)
    ins_auc = np.trapezoid(ins_scores, dx=1.0/steps)
    
    return ins_auc, del_auc, ins_scores, del_scores

def evaluate_aopc(del_scores):
    """
    Area Over Perturbation Curve (AOPC) based on deletion scores.
    """
    # AOPC is usually defined as the average drop in probability 
    # compared to the original unperturbed image over L steps.
    L = len(del_scores)
    orig_score = del_scores[0]
    aopc = sum([orig_score - del_scores[i] for i in range(1, L)]) / L
    return aopc

# BONUS TASK: Proposed Metric - Semantic Consistency Score (SCS)
# Evaluates how consistent the explanation is under minor brightness/contrast perturbations
# that should NOT change the semantic meaning or the true explanation.
def evaluate_semantic_consistency(model, image_tensor, target_class, generation_func, orig_heatmap, device='cpu'):
    """
    Bonus: Evaluate structural similarity/consistency of saliency maps under semantic-preserving transformations.
    """
    # Create slightly brighter image
    bright_image = image_tensor * 1.2
    bright_image = torch.clamp(bright_image, 0, 1) 
    
    # Let's add simple Gaussian noise
    noise = torch.randn_like(image_tensor) * 0.05
    noisy_image = image_tensor + noise
    noisy_image = noisy_image.to(device)
    
    noisy_heatmap = generation_func(model, noisy_image, target_class)
    
    # Calculate Mean Squared Error between the normalized heatmaps
    mse = np.mean((orig_heatmap - noisy_heatmap)**2)
    consistency_score = 1.0 / (1.0 + mse) # Higher is better
    
    return consistency_score, noisy_heatmap
