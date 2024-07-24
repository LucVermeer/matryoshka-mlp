import torch
from utils.kfac import init_vit_model
from utils.data import load_data
from models.vit_b_16 import VisionTransformer
import sys
from models.vit_h_14 import init_vit_h_14
from models.vit_l_16 import init_vit_l_16

# Constants
IMAGE_SIZE = 224
BATCH_SIZE = 8
TOTAL_SAMPLES = 8192
NUM_LAYERS = 12

def gradient_hook_first(layer_no):
    def hook(module, _, grad_output):
        gradients = grad_output[0].abs().sum(dim=[0, 1]).detach()  # Sum gradients over batch and sequence length
        # print("Gradients first layer", gradients.shape)
        if 'joint' in neuron_importance_dict[f"FF_{layer_no}"]:
            neuron_importance_dict[f"FF_{layer_no}"]['joint'] += gradients
        else:
            neuron_importance_dict[f"FF_{layer_no}"]['joint'] = gradients.clone()
    return hook

def gradient_hook_second(layer_no):
    def hook(module, grad_input, _):
        gradients = grad_input[0].abs().detach()  # Sum gradients over batch, height, and width
        print("Gradients second layer", gradients.shape)
        # if 'joint' in neuron_importance_dict[f"FF_{layer_no}"]:
        #     neuron_importance_dict[f"FF_{layer_no}"]['joint'] += gradients
        # else:
        #     neuron_importance_dict[f"FF_{layer_no}"]['joint'] = gradients.clone()
    return hook

def register_hooks(model):
    hooks = []
    for i, layer in enumerate(model.encoder.layers):
        # Register hook for the output of the first linear layer
        hook1 = layer.mlp.linear1.register_backward_hook(gradient_hook_first(i))
        hooks.append(hook1)
        # Register hook for the input of the second linear layer (outputs of the first layer)
        # hook2 = layer.mlp.linear2.register_backward_hook(gradient_hook_second(i))
        # hooks.append(hook2)
    return hooks

def model_run(model, train_loader, checkpoints = {512, 1024, 2048, 4096, 8192}):
    model.train()
    criterion = torch.nn.CrossEntropyLoss()
    samples = 0
    for data, targets in train_loader:
        data = data.to(device)
        targets = targets.to(device)
        outputs = model(data)
        loss = criterion(outputs, targets)
        model.zero_grad()
        loss.backward()
        samples += data.shape[0]
        if samples in checkpoints:
            print(f"Checkpoint at {samples} samples")
            # Create a snapshot of the current dictionary for this checkpoint
            checkpoint_dict = {}
            for key, data in neuron_importance_dict.items():
                # Create a copy of the dictionary entry with normalization by current sample count
                checkpoint_dict[key] = {'joint': data['joint'].clone() / samples}
            
            # Save the snapshot of the dictionary
            # torch.save(checkpoint_dict, f"losses/vit__gradient_importance_{samples}_samples.pth")
            print(f"Gradient dictionary saved at {samples} samples")



if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = init_vit_l_16().to(device)
    hidden_dim = model.encoder.layers[0].mlp.linear1.weight.shape[0]
    num_layers = len(model.encoder.layers)
    print(f"Number of layers: {num_layers}")
    neuron_importance_dict = {f"FF_{layer_no}": {} for layer_no in range(num_layers)}
    
    train_loader = load_data(IMAGE_SIZE, batch_size=BATCH_SIZE, batches=TOTAL_SAMPLES // BATCH_SIZE, mode='train', model='vit_b_16')
    hooks = register_hooks(model)
    model_run(model, train_loader)
    for hook in hooks:
        hook.remove()
    torch.save(neuron_importance_dict, f"losses/vit_{hidden_dim}_gradient_importance_{TOTAL_SAMPLES}_samples.pth")
    sys.exit(0)
    
    hooks = register_hooks(model)
    
    # Run the model
    model_run(model, train_loader)
    
    # Remove hooks after use to prevent memory leak
    for hook in hooks:
        hook.remove()
    
    # Normalize by the total number of samples to get average gradient importance
    for key, data in neuron_importance_dict.items():
        data['joint'] /= TOTAL_SAMPLES
    
    # Print shapes
    for key, data in neuron_importance_dict.items():
        print(f"Layer {key}: {data['joint'].shape}")


    # # Save and print the result
    # torch.save(neuron_importance_dict, f"losses/gradient_importance_{TOTAL_SAMPLES}_samples.pth")
    # print("Gradient dictionary saved")