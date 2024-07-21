'''
This file takes as input a model and a trainloader. As output it gives a neuron importance dictionary, 
where the highest values indicated most important neurons.
It does so by measuring the average absolute activations for the hidden dimension (output of the 
first linear layer of the MLP)
'''
import torch
from utils.kfac import init_vit_model
from utils.data import load_data
from models.vit_h_14 import init_vit_h_14
from models.vit_l_16 import init_vit_l_16

# Constants
NUM_LAYERS = 12
IMAGE_SIZE = 224
BATCH_SIZE = 128
FEATURE_SIZE = 3072
FIRST = True

def hook_fn(layer_no):
    def hook(module, input, output):
        if FIRST:
            print(f"Input dimensions: {input[0].shape}")
            FIRST = False
        activations = input[0].detach().abs()  # Use absolute value of activations
        if 'joint' in neuron_importance_dict[f"FF_{layer_no}"]:
            # Accumulate activations
            neuron_importance_dict[f"FF_{layer_no}"]['joint'] += activations.sum(dim=0)
            neuron_importance_dict[f"FF_{layer_no}"]['count'] += activations.size(0)
        else:
            # Initialize with the first batch
            neuron_importance_dict[f"FF_{layer_no}"]['joint'] = activations.sum(dim=0)
            neuron_importance_dict[f"FF_{layer_no}"]['count'] = activations.size(0)
    return hook


def registering_hooks(model):
    layers = model.encoder.layers
    hooks = []
    for i, layer in enumerate(layers):
        hook = layer.mlp.linear2.register_forward_hook(hook_fn(i))
        hooks.append(hook)
    return hooks


def average_activations():
    for key, data in neuron_importance_dict.items():
        average_activations = data['joint'] / data['count'] 
        neuron_importance_dict[key]['joint'] = average_activations.mean(dim=0) # Average over the sequence length

def model_run(model, trainloader):
    model.eval() 
    with torch.no_grad():
        for data, target in trainloader:
            data = data.to(device)
            output = model(data)
    average_activations()  
    for hook in hooks:
        hook.remove()

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for model in [init_vit_model(), init_vit_l_16(), init_vit_h_14()]:
        FIRST = True
        model = model.to(device)
        hidden_dim = model.encoder.layers[0].mlp.linear1.weight.shape[0]
        print(f"calculating for model with hidden dim {hidden_dim}")
        neuron_importance_dict = {f"FF_{layer_no}": {} for layer_no, _ in enumerate(model.encoder.layers)}
        # print(neuron_importance_dict)
        # Load the datab 
        batch_size = 2
        total = 8192
        if hidden_dim == 5120:
            model_type = 'vit_h_14'
        else:
            model_type = 'vit_b_16' # Image size is same for vit-l-16 model
        train_loader = load_data(IMAGE_SIZE, batch_size=batch_size, batches=total//batch_size, mode='train', model=model_type)

        hooks = registering_hooks(model)

        # Run the model
        model_run(model, train_loader)

        for layer_no, data in neuron_importance_dict.items():
            print(f"Layer {layer_no}: Mean activations size {data['joint'].shape}")

        torch.save(neuron_importance_dict, f"losses/vit_{hidden_dim}_magnitude_{total}_samples.pth")
        print("Dict saved")