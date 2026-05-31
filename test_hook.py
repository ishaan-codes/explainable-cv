import torch
import timm

model = timm.create_model('vit_base_patch16_224', pretrained=False)
attentions = []

def hook(module, input, output):
    print("Hook called!")
    attentions.append(output)

for block in model.blocks:
    block.attn.fused_attn = False
    block.attn.attn_drop.register_forward_hook(hook)

x = torch.randn(1, 3, 224, 224)
model.eval()
with torch.no_grad():
    model(x)

print(f"Number of attentions recorded: {len(attentions)}")
if attentions:
    print(f"Shape of attention matrix: {attentions[0].shape}")
