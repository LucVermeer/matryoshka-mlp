'''
This script applies the gradient based pruning method in an iterative manner.
'''
import torch
from utils.kfac import init_vit_model
from utils.data import load_data
from utils.kfac_to_loss import calculate_loss
from models.vit_b_16 import VisionTransformer
from models.vit_h_14 import init_vit_h_14
from models.vit_l_16 import init_vit_l_16
from vit_surgeon.pruner import Pruner
from vit_surgeon.utils import inv

from utils.curvature import KFAC
import sys
import copy
import gc
# Import defaultdict
from collections import defaultdict

# Constants
IMAGE_SIZE = 224
BATCH_SIZE = 2
TOTAL_SAMPLES = 4096 * 2
# TOTAL_SAMPLES = 2
NUM_LAYERS = 12
MLP_DIM = 3072

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_kfac_dict(curvature):
    damp_g = 0.01
    damp_a = 0.01
    losses = defaultdict(dict)
    mods = curvature.to_hook 
    mlp_dim = mods[0].mlp.linear1.weight.shape[0]
    print(f"MLP dim is {mlp_dim}")

    for layer_i, mod in enumerate(mods):
        if layer_i % 2 == 1:
            structure = 'column'
        else:
            structure = 'row'
        print(f"Computing {structure} losses for layer {layer_i + 1} / {len(mods)}.")
        pruner = Pruner(mod, curvature[mod], eigenfix=False)
        W, G, A, diagonal, _, _ = pruner.WGA()
        G = [Gi.to(W.device) for Gi in G]
        A = [Ai.to(W.device) for Ai in A]

        
        Ginv = [inv(x, damp_g) for x in G]
        Ainv = [inv(x, damp_a) for x in A]
        

        loss = pruner.local_costs(
            W, 
            G, 
            A, 
            diagonal, 
            structure, 
            curvature, 
            obd=True, 
            use_diagonal=False, 
            rank1cost=False, 
            damp_g=damp_g, 
            damp_a=damp_a, 
            Ginv=Ginv, 
            Ainv=Ainv
            )
        
        losses[f"FF_{int(layer_i/2)}"][structure] = loss
    for key in losses.keys():
        losses[key]['joint'] = 0
        for k, v in losses[key].items():
            losses[key]['joint'] += v[:mlp_dim] # omit the bias
    return losses

def get_embedding_dimension_per_layer(pruning_rate, loss_dict):
    all_losses = []
    for layer, data in loss_dict.items():
        for loss in data["joint"]:
            all_losses.append((loss, layer))

    all_losses.sort(reverse=False)

    percentile_index = int(len(all_losses) * (1 - pruning_rate))
    # percentile_index = min(percentile_index, MAX_HIDDEN_DIM)
    print(f"Percentile index: {percentile_index}")
    cutoff_loss_tuple = all_losses[percentile_index]
    cutoff_loss = cutoff_loss_tuple[0]

    neurons_to_prune_per_layer = {}
    for layer, data in loss_dict.items():
        neurons_to_prune_per_layer[layer] = sum(1 for loss in data["joint"] if loss < cutoff_loss)
    values = list(neurons_to_prune_per_layer.values())
    expected_sum = int(3072 * 12 * (1 - pruning_rate))
    assert abs(sum(values) - expected_sum) < 2, f"Using {sum(values)} neurons, expected {expected_sum} neurons for pruning rate {pruning_rate}"
    return values

def get_accumulated_gradient_dict(model):
    def capture_gradients(model, neuron_importance_dict):
        for i, layer in enumerate(model.encoder.layers):
            if 'joint' in neuron_importance_dict[f"FF_{i}"]:
                neuron_importance_dict[f"FF_{i}"]['joint'] += layer.mlp.linear1.weight.grad.abs().sum(dim=1).detach() + layer.mlp.linear2.weight.grad.abs().sum(dim=0).detach()
            else:
                neuron_importance_dict[f"FF_{i}"]['joint'] = layer.mlp.linear1.weight.grad.abs().sum(dim=1).detach() + layer.mlp.linear2.weight.grad.abs().sum(dim=0).detach()
        return neuron_importance_dict

    def model_run(model, train_loader, neuron_importance_dict, checkpoints={512, 1024, 2048, 4096, 8192}):
        model.train()
        # Instead we call zero_grad once to let the gradients accumulate over the whole model run and capture them at the end, simulating a giant batch size
        model.zero_grad()
        criterion = torch.nn.CrossEntropyLoss()
        samples = 0
        correct_predictions = 0
        total_predictions = 0

        # Let gradients accumulate
        for data, targets in train_loader:
            data = data.to(device)
            targets = targets.to(device)
            outputs = model(data)
            loss = criterion(outputs, targets)
            loss.backward()
            samples += data.shape[0]

            # Calculate accuracy
            _, predicted = outputs.max(1)
            correct_predictions += predicted.eq(targets).sum().item()
            total_predictions += targets.size(0)

            # if samples in checkpoints:
            #     neuron_importance_dict = capture_gradients(model, neuron_importance_dict)   
            #     checkpoint_dict = {}
            #     for key, data in neuron_importance_dict.items():
            #         checkpoint_dict[key] = {'joint': data['joint'].clone() / samples}
            #     print(f"Gradient dictionary saved at {samples} samples")

        neuron_importance_dict = capture_gradients(model, neuron_importance_dict)   
        training_accuracy = correct_predictions / total_predictions * 100
        print(f"Training accuracy: {training_accuracy:.2f}%")
        return neuron_importance_dict

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    neuron_importance_dict = {f"FF_{layer_no}": {} for layer_no, _ in enumerate(model.encoder.layers)}

    random_seed = torch.randint(0, 1000, (1,)).item()
    
    train_loader = load_data(IMAGE_SIZE, batch_size=BATCH_SIZE, batches=TOTAL_SAMPLES // BATCH_SIZE, mode='train', seed=random_seed)
    neuron_importance_dict = model_run(model, train_loader, neuron_importance_dict)

    # # Divide by batch size
    # for key, _ in neuron_importance_dict.items():
    #     neuron_importance_dict[key]['joint'] /= (TOTAL_SAMPLES // BATCH_SIZE)

    return neuron_importance_dict

def get_gradient_dict(model):
    def capture_gradients(model, neuron_importance_dict):
        for i, layer in enumerate(model.encoder.layers):
            if 'joint' in neuron_importance_dict[f"FF_{i}"]:
                neuron_importance_dict[f"FF_{i}"]['joint'] += layer.mlp.linear1.weight.grad.abs().sum(dim=1).detach() + layer.mlp.linear2.weight.grad.abs().sum(dim=0).detach()
            else:
                neuron_importance_dict[f"FF_{i}"]['joint'] = layer.mlp.linear1.weight.grad.abs().sum(dim=1).detach() + layer.mlp.linear2.weight.grad.abs().sum(dim=0).detach()
        return neuron_importance_dict

    def model_run(model, train_loader, neuron_importance_dict, checkpoints={512, 1024, 2048, 4096, 8192}):
        model.train()
        criterion = torch.nn.CrossEntropyLoss()
        samples = 0
        correct_predictions = 0
        total_predictions = 0

        for data, targets in train_loader:
            data = data.to(device)
            targets = targets.to(device)
            outputs = model(data)
            loss = criterion(outputs, targets)
            model.zero_grad()
            loss.backward()
            neuron_importance_dict = capture_gradients(model, neuron_importance_dict)
            samples += data.shape[0]

            # Calculate accuracy
            _, predicted = outputs.max(1)
            correct_predictions += predicted.eq(targets).sum().item()
            total_predictions += targets.size(0)

            # if samples in checkpoints:
            #     checkpoint_dict = {}
            #     for key, data in neuron_importance_dict.items():
            #         checkpoint_dict[key] = {'joint': data['joint'].clone() / samples}
            #     print(f"Gradient dictionary saved at {samples} samples")

        training_accuracy = correct_predictions / total_predictions * 100
        print(f"Training accuracy: {training_accuracy:.2f}%")
        return neuron_importance_dict

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    neuron_importance_dict = {f"FF_{layer_no}": {} for layer_no, _ in enumerate(model.encoder.layers)}

    random_seed = torch.randint(0, 1000, (1,)).item()
    
    train_loader = load_data(IMAGE_SIZE, batch_size=BATCH_SIZE, batches=TOTAL_SAMPLES // BATCH_SIZE, mode='train', seed=random_seed)
    neuron_importance_dict = model_run(model, train_loader, neuron_importance_dict)
    print(f"Neuron dict entry shape: {neuron_importance_dict['FF_0']['joint'].shape}")

    for key, _ in neuron_importance_dict.items():
        neuron_importance_dict[key]['joint'] /= (TOTAL_SAMPLES // BATCH_SIZE)

    return neuron_importance_dict



def get_gradient_dict_hooks(model):
    def gradient_hook_first(layer_no):
        def hook(module, _, grad_output):
            gradients = grad_output[0].abs().sum(dim=[0, 1]).detach()  # Sum gradients over batch and seq_len
            # print("Gradients first layer", gradients.shape)
            if 'joint' in neuron_importance_dict[f"FF_{layer_no}"]:
                neuron_importance_dict[f"FF_{layer_no}"]['joint'] += gradients
            else:
                neuron_importance_dict[f"FF_{layer_no}"]['joint'] = gradients.clone()
        return hook

    def register_hooks(model):
        hooks = []
        for i, layer in enumerate(model.encoder.layers):
            # Register hook for the output of the first linear layer
            hook1 = layer.mlp.linear1.register_full_backward_hook(gradient_hook_first(i))
            hooks.append(hook1)
            # Register hook for the input of the second linear layer (outputs of the first layer)
            # hook2 = layer.mlp.linear2.register_backward_hook(gradient_hook_second(i))
            # hooks.append(hook2)
        return hooks

    def model_run(model, train_loader, checkpoints = {512, 1024, 2048, 4096}):
        model.train()
        criterion = torch.nn.CrossEntropyLoss()
        samples = 0
        for data, targets in train_loader:
            data = data.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(data)
            loss = criterion(outputs, targets)
            model.zero_grad()
            loss.backward()
            samples += data.shape[0]
            if samples in checkpoints:
                # Create a snapshot of the current dictionary for this checkpoint
                checkpoint_dict = {}
                for key, data in neuron_importance_dict.items():
                    # Create a copy of the dictionary entry with normalization by current sample count
                    checkpoint_dict[key] = {'joint': data['joint'].clone() / samples}
                
                # Save the snapshot of the dictionary
                # torch.save(checkpoint_dict, f"losses/gradient_importance_{samples}_samples_{pruning_rate}_pr.pth")
                print(f"Gradient dictionary saved at {samples} samples")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    neuron_importance_dict = {f"FF_{layer_no}": {} for layer_no, _ in enumerate(model.encoder.layers)}

    model_type = 'vit_h_14' if model.encoder.layers[0].mlp.linear1.weight.shape[0] == 5120 else 'vit_b_16'
    
    train_loader = load_data(IMAGE_SIZE, batch_size=BATCH_SIZE, batches=TOTAL_SAMPLES // BATCH_SIZE, mode='train', model=model_type)
    hooks = register_hooks(model)
    model_run(model, train_loader)
    for hook in hooks:
        hook.remove()

    # Normalize by the total number of samples to get average gradient importance
    for key, _ in neuron_importance_dict.items():
        neuron_importance_dict[key]['joint'] /= TOTAL_SAMPLES
    
    # Print shapes
    for key, data in neuron_importance_dict.items():
        print(f"Layer {key}: {data['joint'].shape}")


    # # Save and print the result
    hidden_dim = model.encoder.layers[0].mlp.linear1.weight.shape[0]
    torch.save(neuron_importance_dict, f"losses/vit_{hidden_dim}_gradient_hooks{TOTAL_SAMPLES}_samples.pth")
    print("Gradient dictionary saved")
    return neuron_importance_dict


def permute_weights_based_on_loss(loss_dict, model, descending=True):
    '''
    Note that: when a slicing dimension is used, the gradients of the weight matrix will be the original size, but the weight.grad 
    will contain zeros for the pruned neurons. This is because the gradients are calculated for the entire weight matrix, but because
    the sliced neurons are not used in the forward pass, the gradients are zero. This is why we can safely use the loss_dict based on the original weight.grad
    to permute the weights.s
    '''
    model_copy = copy.deepcopy(model).to(device)
    num_layers = len(model.encoder.layers)
    mlp_dim = model.encoder.layers[0].mlp.linear1.weight.shape[0]
    for layer in range(num_layers): 
        # print(f"Processing layer {layer}")
        joint_losses = loss_dict[f"FF_{layer}"]['joint']
        print("Joint losses", joint_losses.shape)
        
        # Calculate the mean losses and get indices for sorting
        _, permutation = torch.sort(joint_losses, descending=descending) 

        # Pad permutation for pruned models
        if len(permutation) < mlp_dim:
            permutation = torch.concat((permutation, torch.arange(len(permutation), mlp_dim).to(device)), dim=0)
        print("Permutation size", permutation.shape)
        permutation = permutation.to(device)
        encoder_layer = model_copy.encoder.layers[layer]

        # Permute the weights and biases for linear1
        linear1_weight = encoder_layer.mlp.linear1.weight.data
        linear1_bias = encoder_layer.mlp.linear1.bias.data

        encoder_layer.mlp.linear1.weight.data = linear1_weight[permutation, :]
        encoder_layer.mlp.linear1.bias.data = linear1_bias[permutation]

        linear2_weight = encoder_layer.mlp.linear2.weight.data
        encoder_layer.mlp.linear2.weight.data = linear2_weight[:, permutation]

    return model_copy

def iteratively_reorder_model(model, start = 0.0, end = 0.4, step_size = 0.1):
    pruning_rates = torch.arange(start, end + step_size, step_size)
    num_layers = len(model.encoder.layers)
    mlp_dim = model.encoder.layers[0].mlp.linear1.weight.shape[0]
    print(f"MLP dimension: {mlp_dim}")

    for pruning_rate in pruning_rates:
        print(f"Pruning model with pruning rate {pruning_rate}")
        m_list_uniform = [int(mlp_dim * (1 - pruning_rate))] * num_layers
        model.update_m_list(m_list_uniform)

        print("Calculating gradient for pruning_ rate", pruning_rate)
        gradient_dict = get_gradient_dict(model)

        print("Reordering model for pruning_rate", pruning_rate)
        model = permute_weights_based_on_loss(gradient_dict, model)

    path =  f"weights/vit_{mlp_dim}_mat_grad_hook_iter.pth"
    print(f"Saving model to {path}")
    torch.save(model.state_dict(), path)
    torch.save(gradient_dict, f"losses/vit_{mlp_dim}_grad_weights_{TOTAL_SAMPLES}_samples.pth")

def global_iteratively_reorder_model(start = 0.0, end = 0.7, step_size = 0.01, layer_wise=False):
    model = VisionTransformer(
        image_size=IMAGE_SIZE, patch_size=16, hidden_dim=768,
        num_heads=12, num_layers=NUM_LAYERS, mlp_dim=MLP_DIM,
        num_classes=1000, dropout=0.0, m_list=None
    ).to(device)
    model.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))
    pruning_rates = torch.arange(start, end, step_size)

    loss_dict = get_gradient_dict(model)
    reordered_model = permute_weights_based_on_loss(loss_dict, model)
    del model

    for pruning_rate in pruning_rates:
        print("Pruning model with pruning rate", pruning_rate)
        m_list = get_embedding_dimension_per_layer(pruning_rate, loss_dict)
        print(m_list)
        reordered_model.update_m_list(m_list)
        print("Calculating gradient for pruning_ rate", pruning_rate)
        gradient_dict = get_gradient_dict(reordered_model)
        print("Reordering model for pruning_rate", pruning_rate)
        reordered_model = permute_weights_based_on_loss(gradient_dict, reordered_model)
        if pruning_rate % 0.1 == 0:
            print(f"Saving model at pruning rate {pruning_rate}")
            torch.save(reordered_model.state_dict(), f"weights/vit_b_16_mat_gradient_importance_{pruning_rate}_global_thresh.pth")
            torch.save(gradient_dict, f"losses/gradient_importance_{pruning_rate}_global_thresh.pth")
    print("Saving reordered model")

    torch.save(reordered_model.state_dict(), f"weights/vit_b_16_mat_gradient_importance_{str(step_size).replace('.', '_')}_steps_global_thresh.pth")
    torch.save(gradient_dict, f"losses/gradient_importance_{str(step_size).replace('.', '_')}_steps_global.pth")

def layer_wise_iteratively_reorder_model(start = 0.0, end = 0.7, step_size = 0.1, layer_wise=False, back_to_front=False):
    reordered_model = VisionTransformer(
        image_size=IMAGE_SIZE, patch_size=16, hidden_dim=768,
        num_heads=12, num_layers=NUM_LAYERS, mlp_dim=MLP_DIM,
        num_classes=1000, dropout=0.0, m_list=None
    ).to(device)
    reordered_model.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))
    pruning_rates = torch.arange(start, end, step_size)

    for pruning_rate in pruning_rates:
        # We want to reorder layer wise
        for layer in range(1, NUM_LAYERS + 1):
            print(f"Pruning layer {layer} with pruning rate {pruning_rate}")
            if not back_to_front:
                m_list_uniform = [int(MLP_DIM * (1 - pruning_rate))] * layer + [int(MLP_DIM * (1 - (pruning_rate - step_size)))] * (NUM_LAYERS - layer)
            else:
                m_list_uniform = [int(MLP_DIM * (1 - (pruning_rate - step_size)))] * layer + [int(MLP_DIM * (1 - pruning_rate))] * (NUM_LAYERS - layer)
            model = VisionTransformer(
                image_size=IMAGE_SIZE, patch_size=16, hidden_dim=768,
                num_heads=12, num_layers=NUM_LAYERS, mlp_dim=MLP_DIM,
                num_classes=1000, dropout=0.0, m_list=m_list_uniform
            ).to(device)
            model.load_state_dict(reordered_model.state_dict())
            print("Calculating gradient for pruning_ rate", pruning_rate)
            gradient_dict = get_gradient_dict(model)
            print("Reordering model for pruning_rate", pruning_rate)
            reordered_model = permute_weights_based_on_loss(gradient_dict, model)
            del model
            gc.collect()
    print("Saving reordered model")

    if back_to_front:
        order = "btf"
    else:
        order = "ftb"

    torch.save(reordered_model.state_dict(), f"weights/vit_b_16_mat_pruned_per_layer_param_grad_{order}.pth")
    torch.save(gradient_dict, f"losses/gradient_importance_{TOTAL_SAMPLES}_samples_layer_wise.pth")

def layer_wise_iteratively_reorder_model_grad_inputs(start = 0.0, end = 0.7, step_size = 0.1, layer_wise=False, back_to_front=False):
    reordered_model = VisionTransformer(
        image_size=IMAGE_SIZE, patch_size=16, hidden_dim=768,
        num_heads=12, num_layers=NUM_LAYERS, mlp_dim=MLP_DIM,
        num_classes=1000, dropout=0.0, m_list=None
    ).to(device)
    reordered_model.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))
    pruning_rates = torch.arange(start, end, step_size)

    for pruning_rate in pruning_rates:
        # We want to reorder layer wise
        for layer in range(1, NUM_LAYERS + 1):
            print(f"Pruning layer {layer} with pruning rate {pruning_rate}")
            if not back_to_front:
                m_list_uniform = [int(MLP_DIM * (1 - pruning_rate))] * layer + [int(MLP_DIM * (1 - (pruning_rate - step_size)))] * (NUM_LAYERS - layer)
            else:
                m_list_uniform = [int(MLP_DIM * (1 - (pruning_rate - step_size)))] * layer + [int(MLP_DIM * (1 - pruning_rate))] * (NUM_LAYERS - layer)
            model = VisionTransformer(
                image_size=IMAGE_SIZE, patch_size=16, hidden_dim=768,
                num_heads=12, num_layers=NUM_LAYERS, mlp_dim=MLP_DIM,
                num_classes=1000, dropout=0.0, m_list=m_list_uniform
            ).to(device)
            model.load_state_dict(reordered_model.state_dict())
            print("Calculating gradient for pruning_ rate", pruning_rate)
            gradient_dict = get_gradient_dict_hooks(model, pruning_rate)
            print("Reordering model for pruning_rate", pruning_rate)
            reordered_model = permute_weights_based_on_loss(gradient_dict, model)
            del model
            gc.collect()
    print("Saving reordered model")

    if back_to_front:
        order = "btf"
    else:
        order = "ftb"

    torch.save(reordered_model.state_dict(), f"weights/vit_b_16_mat_pruned_per_layer_inp_grad_{order}.pth")
    torch.save(gradient_dict, f"losses/gradient_inp_importance_{TOTAL_SAMPLES}_samples_layer_wise.pth")

def reorder_model_kfac(model):
    '''
    Load the trainloader
    Get the KFAC
    Compute loss from the KFAC
    Reorder the model
    '''
    # model = torch.compile(model)
    hidden_dim = model.encoder.layers[0].mlp.linear1.weight.shape[0]
    
    BATCH_SIZE = 2
    model_type = 'vit_h_14' if model.encoder.layers[0].mlp.linear1.weight.shape[0] == 5120 else 'vit_b_16' # This is for selecting the image size in the dataloader
    random_number = torch.randint(0, 1000, (1,)).item()
    train_loader = load_data(IMAGE_SIZE, batch_size=BATCH_SIZE, batches=TOTAL_SAMPLES // BATCH_SIZE, mode='train', seed=random_number, model=model_type)
    print(f"Calculating KFAC based on {TOTAL_SAMPLES} samples")
    kfac = KFAC(model, train_loader, fisher_samples=0, krank=1, use_iad=False, nsamples=BATCH_SIZE)
    print("Calculating loss dict")
    loss_dict = get_kfac_dict(kfac)
    # Save loss dict
    torch.save(loss_dict, f"losses/vit_{hidden_dim}_kfac.pth")
    # Print shapes in loss_dict['FF_0']['joint'].shape
    print(f"Loss dict {loss_dict}")
    print(f"Loss dict shape: {loss_dict['FF_0']['joint'].shape}")
    reordered_model = permute_weights_based_on_loss(loss_dict, model).to(device)
    assert not torch.equal(model.encoder.layers[0].mlp.linear1.weight[:3], reordered_model.encoder.layers[0].mlp.linear1.weight)[:3], "Model was not reordered"
    print(f"MLP dim size: {reordered_model.encoder.layers[0].mlp.linear1.weight.shape[0]}")
    # reordered_model.update_m_list([int(hidden_dim * (1 - pruning_rate))] * num_layers)  
    path = f"weights/vit_{hidden_dim}_kfac.pth"
    print(f"Saving model to {path}")
    torch.save(reordered_model.state_dict(), path)
    return


if __name__ == "__main__":
    # model = init_vit_h_14().to(device) 
    model = init_vit_model().to(device)
    # model = init_vit_l_16().to(device)
    # reorder_model_kfac(model)
    # IMAGE_SIZE = 518
    iteratively_reorder_model(model)
