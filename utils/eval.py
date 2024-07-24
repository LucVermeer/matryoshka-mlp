import torch
from models.vit_b_16 import VisionTransformer
import time
from utils.data import load_data
import argparse
import wandb
from utils.secrets import WANDB_KEY
import pandas as pd
import os
import logging
from utils.weight_reorder import get_randomly_ordered_weights
from utils.iter_gradient import permute_weights_based_on_loss
from utils.kfac import init_vit_model
from torchvision.models import vit_b_16, ViT_B_16_Weights
from models.vit_h_14 import init_vit_h_14
from models.vit_l_16 import init_vit_l_16
import torch._dynamo


NUM_LAYERS = 12
IMAGE_SIZE = 224
MAX_HIDDEN_DIM = 3072

# Init logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


@torch.no_grad()
def evaluate_model(model, test_loader, device):
    model.eval()
    torch._dynamo.reset()
    model = torch.compile(model)
    correct_top1 = 0
    correct_top5 = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, top5_preds = torch.topk(outputs.data, k=5, dim=1)
            correct_top1 += (top5_preds[:, 0] == labels).sum().item()
            correct_top5 += (top5_preds == labels.view(-1, 1)).sum().item()
            total += labels.size(0)
    top1_accuracy = 100 * correct_top1 / total
    top5_accuracy = 100 * correct_top5 / total
    return top1_accuracy, top5_accuracy

def get_embedding_dimension_per_layer(pruning_rate, loss_dict):
    all_losses = []
    for layer, data in loss_dict.items():
        for loss in data["joint"]:
            all_losses.append((loss, layer))

    all_losses.sort(reverse=False)

    percentile_index = int(len(all_losses) * (1 - pruning_rate))
    print(f"Percentile index: {percentile_index}, length of all losses: {len(all_losses)}, pruning rate: {pruning_rate}")
    # percentile_index = min(percentile_index, MAX_HIDDEN_DIM)
    print(f"Percentile index: {percentile_index}")
    cutoff_loss_tuple = all_losses[percentile_index]
    cutoff_loss = cutoff_loss_tuple[0]

    neurons_to_prune_per_layer = {}
    for layer, data in loss_dict.items():
        neurons_to_prune_per_layer[layer] = sum(1 for loss in data["joint"] if loss < cutoff_loss)
    values = list(neurons_to_prune_per_layer.values())
    # expected_sum = int(3072 * 12 * (1 - pruning_rate))
    # assert abs(sum(values) - expected_sum) < 2, f"Using {sum(values)} neurons, expected {expected_sum} neurons for pruning rate {pruning_rate}"
    return values

@torch.no_grad()
def get_baseline(model, seed=0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = load_data(IMAGE_SIZE, mode='val', subset_percent=0.2, seed=seed)
    loss_type = args.method
    wandb.init(project="thesis", config={
        "pruning_rates": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "architecture": "ViT",
        "dataset": "ImageNet1K",
    })
    
    results_file = 'results/evaluation_results.csv'
    if os.path.exists(results_file):
        results_df = pd.read_csv(results_file)
        last_run = results_df['run'].max()


    model = VisionTransformer(
        image_size=IMAGE_SIZE, patch_size=16, hidden_dim=768,
        num_heads=12, num_layers=NUM_LAYERS, mlp_dim=3072,
        num_classes=1000, dropout=0.0, m_list=None
    ).to(device)
    model.load_state_dict(
        torch.load("weights/vit_b_16_mat.pth")
    )
    random_model = get_randomly_ordered_weights(model, seed)
    
    current_run = last_run + 1
    sample_size = None
    for pruning_rate in wandb.config.pruning_rates:
        print(f"Pruning rate: {pruning_rate}")
        # Uniform pruning across all layers
        m_list_uniform = [int(3072 * (1 - pruning_rate))] * NUM_LAYERS
        # Layer-specific pruning
        strategy = 'random_baseline'

        model = VisionTransformer(
            image_size=IMAGE_SIZE, patch_size=16, hidden_dim=768,
            num_heads=12, num_layers=NUM_LAYERS, mlp_dim=3072,
            num_classes=1000, dropout=0.0, m_list=m_list_uniform
        ).to(device)
        model.load_state_dict(
            random_model.state_dict()
        )
        start_time = time.time()
        top1_accuracy, top5_accuracy = evaluate_model(model, test_loader, device)
        end_time = time.time()
                        
        new_results = pd.DataFrame({
            'run': [current_run],
            'pruning_rate': [pruning_rate],
            'top1_accuracy': [top1_accuracy],
            'top5_accuracy': [top5_accuracy],
            'strategy': [strategy],
            'sample_size': [None],
            'evaluation_time': [end_time - start_time],
            'seed': seed,
        })

        results_df = pd.concat([new_results, results_df], ignore_index=True)
        results_df.to_csv(results_file, index=False)

        print(f"Sample size: {sample_size}, Pruning strategy {strategy}, Rate {pruning_rate}: Top1 {top1_accuracy}%, Top5 {top5_accuracy}%, Time {end_time - start_time}s")

@torch.no_grad()
def get_logging_df(results_file = 'results/evaluation_results.csv'):
    if os.path.exists(results_file):
        results_df = pd.read_csv(results_file)
        last_run = results_df['run'].max()
    else:
        results_df = pd.DataFrame(columns=['run', 
                                           'pruning_rate', 
                                           'top1_accuracy', 
                                           'top5_accuracy', 
                                           'strategy', 
                                           'sample_size', 
                                           'evaluation_time', 
                                           'kfac_file'])
        last_run = -1
    
    current_run = last_run + 1   
    return results_df, current_run


@torch.no_grad()
def kfac_sample_count_experiment():
    wandb.login(key=WANDB_KEY)   

    # loss_dict = torch.load("losses/losses_kfac_train.pth")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = load_data(IMAGE_SIZE, mode='val', subset_percent=0.2)
    loss_type = "kfac" if argparser.parse_args().kfac else "default"
    wandb.init(project="thesis", config={
        "pruning_rates": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "architecture": "ViT",
        "dataset": "ImageNet1K",
    })
    
    results_file = 'results/evaluation_results.csv'
    if os.path.exists(results_file):
        results_df = pd.read_csv(results_file)
        last_run = results_df['run'].max()
    else:
        results_df = pd.DataFrame(columns=['run', 
                                           'pruning_rate', 
                                           'top1_accuracy', 
                                           'top5_accuracy', 
                                           'strategy', 
                                           'sample_size', 
                                           'evaluation_time', 
                                           'kfac_file'])
        last_run = -1
    
    current_run = last_run + 1

    SAMPLE_SIZES = [1, 10, 100, 1000, 10000]

    for sample_size in SAMPLE_SIZES:
        loss_dict = torch.load(f"losses/kfac_{str(sample_size)}_samples.pth")
        for pruning_rate in wandb.config.pruning_rates:
            print(f"Pruning rate: {pruning_rate}")
            # Uniform pruning across all layers
            m_list_uniform = [int(3072 * (1 - pruning_rate))] * NUM_LAYERS
            # Layer-specific pruning
            m_list_specific = get_embedding_dimension_per_layer(pruning_rate, loss_dict)
            assert abs(sum(m_list_uniform) - sum(m_list_specific)) <= 12, f"Expected uniform and specific strategies to have same amount of total neurons, but got {sum(m_list_uniform)} for uniform, and {sum(m_list_specific)} for specific strategy."
            # for m_list, strategy in zip([m_list_uniform, m_list_specific], ['uniform', 'specific']):
            strategy = 'uniform'
            model = VisionTransformer(
                image_size=IMAGE_SIZE, patch_size=16, hidden_dim=768,
                num_heads=12, num_layers=NUM_LAYERS, mlp_dim=3072,
                num_classes=1000, dropout=0.0, m_list=m_list_uniform
            ).to(device)
            kfac_file = f"weights/vit_b_16_reordered_{loss_type}_{str(sample_size)}_samples.pth"

            model.load_state_dict(
                torch.load(kfac_file)
                )
            
            original_model = init_vit_model().to(device)
            assert not torch.equal(original_model.encoder.layers[0].mlp.linear1.weight.data, model.encoder.layers[0].mlp.linear1.weight.data), "Loaded model should not be equal to original model"
            start_time = time.time()
            top1_accuracy, top5_accuracy = evaluate_model(model, test_loader, device)
            end_time = time.time()

            # # Log results to wandb
            wandb.log({
                'pruning_rate': pruning_rate,
                'top1_accuracy': top1_accuracy,
                'top5_accuracy': top5_accuracy,
                'strategy': strategy,
                'sample_size': sample_size,
                'evaluation_time': end_time - start_time
            })
                            
            new_results = pd.DataFrame({
                'run': [current_run],
                'pruning_rate': [pruning_rate],
                'top1_accuracy': [top1_accuracy],
                'top5_accuracy': [top5_accuracy],
                'strategy': [strategy],
                'sample_size': [sample_size],
                'evaluation_time': [end_time - start_time],
                'kfac_file': kfac_file,
                'method': args.method
            })

            results_df = pd.concat([new_results, results_df], ignore_index=True)
            results_df.to_csv(results_file, index=False)

            print(f"Sample size: {sample_size}, Pruning strategy {strategy}, Rate {pruning_rate}: Top1 {top1_accuracy}%, Top5 {top5_accuracy}%, Time {end_time - start_time}s")

@torch.no_grad()
def compare_mat_to_orig():    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained_model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1).to(device)
    matryoshka_vit = VisionTransformer(
        image_size=224,
        patch_size=16,
        hidden_dim=768,
        num_heads=12,
        num_layers=12,
        mlp_dim=3072,
        num_classes=1000,
        # m_list=[3072, 1536, 768, 384, 3072, 1536, 768, 384, 3072, 1536, 768, 384],
    ).to(device)
    matryoshka_vit_2 = VisionTransformer(
        image_size=224,
        patch_size=16,
        hidden_dim=768,
        num_heads=12,
        num_layers=12,
        mlp_dim=3072,
        num_classes=1000,
        # m_list=[3072, 1536, 768, 384, 3072, 1536, 768, 384, 3072, 1536, 768, 384],
    ).to(device)

    matryoshka_vit.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))
    matryoshka_vit_2.load_state_dict(torch.load("weights/vit_b_16_mat_2.pth"))
    
    test_loader = load_data(IMAGE_SIZE, mode='val', subset_percent=0.2)
    results_file = 'results/evaluation_results.csv'
    results_df, current_run = get_logging_df()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_names = ["matryoshka_vit", "matryoshka_vit_2", "pretrained_model"]

    for i, model in enumerate([matryoshka_vit, matryoshka_vit_2, pretrained_model]):
        start_time = time.time()
        top1_acc, top5_acc = evaluate_model(model, test_loader, device)
        end_time = time.time()
        new_results = pd.DataFrame({
            'run': [current_run],
            'pruning_rate': [0],
            'top1_accuracy': [top1_acc],
            'top5_accuracy': [top5_acc],
            'strategy': [model_names[i]],
            'sample_size': [None],
            'evaluation_time': [end_time - start_time],
            'kfac_file': None,
            'method': args.method
        })

        results_df = pd.concat([new_results, results_df], ignore_index=True)
        results_df.to_csv(results_file, index=False)

        
        print(f"Sample size: {None}, Pruning strategy {'baseline'}, Rate {0}: Top1 {top1_acc}%, Top5 {top5_acc}%, Time {end_time - start_time}s")

@torch.no_grad()
def magnitude_based_evaluation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_dict = torch.load("losses/magnitude_5000_samples.pth")
    model = init_vit_model().to(device)
    # model.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))
    test_loader = load_data(IMAGE_SIZE, mode='val', subset_percent=0.2)
    results_file = 'results/evaluation_results.csv'
    results_df, current_run = get_logging_df()
    strategy = 'magnitude_uniform'
    original_model = init_vit_model().to(device)

    num_layer = len(model.encoder.layers)
      
    for pruning_rate in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        for descending in [True, False]:
            m_list_uniform = [int(3072 * (1 - pruning_rate))] * num_layer
            model = VisionTransformer(
                image_size=IMAGE_SIZE, patch_size=16, hidden_dim=768,
                num_heads=12, num_layers=NUM_LAYERS, mlp_dim=3072,
                num_classes=1000, dropout=0.0, m_list=m_list_uniform
            ).to(device) 
            model.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))
            reordered_model = permute_weights_based_on_loss(loss_dict, model, descending=descending)
            
            assert not torch.equal(reordered_model.encoder.layers[0].mlp.linear1.weight.data, model.encoder.layers[0].mlp.linear1.weight.data), "Loaded model should not be equal to original model"
            # model.load_state_dict(torch.load("weights/vit_b_16_reordered_magnitude_5000_samples.pth"))
            start_time = time.time()
            top1_acc, top5_acc = evaluate_model(reordered_model, test_loader, device)
            end_time = time.time()                            
            new_results = pd.DataFrame({
                'run': [current_run],
                'pruning_rate': [pruning_rate],
                'top1_accuracy': [top1_acc],
                'top5_accuracy': [top5_acc],
                'strategy': [strategy],
                'sample_size': [5000],
                'evaluation_time': [end_time - start_time],
                'kfac_file': None,
                'descending': descending,
                'method': args.method
            })

            results_df = pd.concat([new_results, results_df], ignore_index=True)
            results_df.to_csv(results_file, index=False)

def compare_model_weights(og_model, reordered_model):
    for (name1, param1), (name2, param2) in zip(og_model.named_parameters(), reordered_model.named_parameters()):
        if param1.size() != param2.size():
            print(f"Mismatch found: {name1} vs {name2} -> {param1.size()} != {param2.size()}")
            return False
    return True    
    
@torch.no_grad()
def evaluate_loss_dict(loss_dict_file, og_model, results_file='results/evaluation_results.csv', global_thresholding=False, descending=True):
    print(f"Evaluating loss dict {loss_dict_file}")
    # loss_dict = torch.load(loss_dict_file)
    # Init model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    og_model = og_model.to(device)

    results_df, current_run = get_logging_df(results_file)

    loss_dict = torch.load(loss_dict_file)

    hidden_dim = og_model.encoder.layers[0].mlp.linear1.weight.shape[0]
    print("\tThe MLP dimension is", hidden_dim)

    reordered_model = permute_weights_based_on_loss(loss_dict, og_model, descending=descending)
    num_layers = len(reordered_model.encoder.layers)
    assert not torch.equal(og_model.encoder.layers[0].mlp.linear1.weight.data, reordered_model.encoder.layers[0].mlp.linear1.weight.data), "Loaded model weight should not have same order to original model"
    assert compare_model_weights(og_model, reordered_model), "Model weights should be the same size"

    # Load data
    test_loader = load_data(IMAGE_SIZE, mode='val', subset_percent=0.2)
    if hidden_dim == 5120:
        test_loader = load_data(IMAGE_SIZE, mode='val', subset_percent=0.2, model='vit_h_14')
    for pruning_rate in [0.1, 0.2, 0.3, 0.4]:
        if global_thresholding:
            m_list_uniform = get_embedding_dimension_per_layer(pruning_rate, loss_dict)
        else:
            m_list_uniform =[int(hidden_dim * (1 - pruning_rate))] * num_layers
        reordered_model.update_m_list(m_list_uniform)

        # torch._dynamo.reset()
        # compiled_model = torch.compile(reordered_model)
        start_time = time.time()
        top1_acc, top5_acc = evaluate_model(reordered_model, test_loader, device)
        end_time = time.time()                            
        new_results = pd.DataFrame({
            'run': [current_run],
            'pruning_rate': [pruning_rate],
            'top1_accuracy': [top1_acc],
            'top5_accuracy': [top5_acc],
            'strategy': 'kfac',
            'sample_size': loss_dict_file.split("_")[-2],
            'evaluation_time': [end_time - start_time],
            'loss_file': loss_dict_file,
            'descending': descending,
            'thresholding': 'global' if global_thresholding else 'local'
        })

        results_df = pd.concat([new_results, results_df], ignore_index=True)
        results_df.to_csv(results_file, index=False)

@torch.no_grad()
def evaluate_weights(weight_path, random_reordering=False):    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = load_data(IMAGE_SIZE, mode='val', subset_percent=0.2)

    if '4096' in weight_path:
        og_model = init_vit_l_16().to(device)
        results_file = 'results/evaluation_l_model.csv'
        reordered_model = init_vit_l_16().to(device)

    elif '5120' in weight_path:
        og_model = init_vit_h_14().to(device)
        results_file = 'results/evaluation_h_model.csv'
        reordered_model = init_vit_h_14().to(device)
        test_loader = load_data(IMAGE_SIZE, mode='val', subset_percent=0.2, model='vit_h_14')
    else:
        og_model = init_vit_model().to(device)
        results_file = 'results/evaluation_results.csv'
        reordered_model = init_vit_model().to(device)
    
    results_df, current_run = get_logging_df(results_file)
    mlp_dim = reordered_model.encoder.layers[0].mlp.linear1.weight.shape[0]
    print("\tThe MLP dimension is", mlp_dim)
    reordered_weights = torch.load(weight_path)
    # Check mlp dimension of weights
    print("\tThe MLP dimension of the loaded weights is", reordered_weights['encoder.layers.encoder_layer_0.mlp.linear1.weight'].shape)
    reordered_model.load_state_dict(torch.load(weight_path))
    # assert not torch.equal(og_model.encoder.layers[0].mlp.linear1.weight.data[:3], reordered_model.encoder.layers[0].mlp.linear1.weight.data[:3]), "Loaded model should not be equal to original model"
    del og_model
    # Load data
    if random_reordering:
        rand_int = torch.randint(0, 10000, (1,)).item()
        reordered_model = get_randomly_ordered_weights(reordered_model, seed=rand_int)

    num_layers = len(reordered_model.encoder.layers)

    for pruning_rate in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        m_list_uniform = [int(mlp_dim * (1 - pruning_rate))] * num_layers
        reordered_model.update_m_list(m_list_uniform)
        # eval_model = torch.compile(reordered_model)
        # torch._dynamo.reset() # Reset dynamo to recompile model
        # compiled_model = torch.compile(reordered_model)
        start_time = time.time()
        top1_acc, top5_acc = evaluate_model(reordered_model, test_loader, device)
        end_time = time.time()                            
        new_results = pd.DataFrame({
            'run': [current_run],
            'pruning_rate': [pruning_rate],
            'top1_accuracy': [top1_acc],
            'top5_accuracy': [top5_acc],
            'strategy': 'random' if random_reordering else 'gradient iter',
            'sample_size': 8192,
            'evaluation_time': [end_time - start_time],
            'loss_file': weight_path,
            'descending': True,
            'pruning_order': 'btf' if 'btf' in weight_path else 'ftb'
        })

        results_df = pd.concat([new_results, results_df], ignore_index=True)
        results_df.to_csv(results_file, index=False)

@torch.no_grad()
def evaluate_huge_weights(weight_path):    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_file = 'results/evaluation_results.csv'
    results_df, current_run = get_logging_df(results_file)

    model = init_vit_h_14().to(device)
    mlp_dim = model.encoder.layers[0].mlp.linear1.weight.shape[0]
    print(mlp_dim)
    model.load_state_dict(torch.load(weight_path))

    num_layers = len(model.encoder.layers)
    descending = None
    # model = permute_weights_based_on_loss(torch.load("losses/vit_h_14_gradient_importance_8192_samples.pth"), og_model, descending=descending)
    # assert not torch.equal(model.encoder.layers[0].mlp.linear1.weight[:3], og_model.encoder.layers[0].mlp.linear1.weight[:3]), "Model should not be equal to original model"
    # del og_model
    # Load data
    test_loader = load_data(IMAGE_SIZE, mode='val', subset_percent=0.2, model='vit_h_14')

    for pruning_rate in [0.1, 0.2, 0.3, 0.4, 0.5]:
        print(f"Pruning rate: {pruning_rate}")
        m_list_uniform = [int(mlp_dim * (1 - pruning_rate))] * num_layers
        model.update_m_list(m_list_uniform)

        eval_model = torch.compile(model)
        
        # assert not torch.equal(og_model.encoder.layers[0].mlp.linear1.weight.data, reordered_model.encoder.layers[0].mlp.linear1.weight.data), "Loaded model should not be equal to original model"
        start_time = time.time()
        top1_acc, top5_acc = evaluate_model(eval_model, test_loader, device)
        end_time = time.time()                            
        new_results = pd.DataFrame({
            'run': [current_run],
            'pruning_rate': [pruning_rate],
            'top1_accuracy': [top1_acc],
            'top5_accuracy': [top5_acc],
            'strategy': 'gradient iter for vith14 model',
            'sample_size': None,
            'evaluation_time': [end_time - start_time],
            'loss_file': weight_path,
            'descending': descending,
            'pruning_order': None
        })

        results_df = pd.concat([new_results, results_df], ignore_index=True)
        results_df.to_csv(results_file, index=False)


def evaluate_layers(weight_path):    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    og_model = init_vit_model().to(device)

    results_file = 'results/evaluation_results.csv'
    results_df, current_run = get_logging_df()

    reordered_model = VisionTransformer(
        image_size=IMAGE_SIZE, patch_size=16, hidden_dim=768,
        num_heads=12, num_layers=NUM_LAYERS, mlp_dim=3072,
        num_classes=1000, dropout=0.0, m_list=None
    ).to(device)
    reordered_model.load_state_dict(torch.load(weight_path))

    # Load data
    test_loader = load_data(IMAGE_SIZE, mode='val', subset_percent=0.2)
    for pruning_rate in [0.2, 0.3, 0.4, 0.5, 0.6]:
        for layer in range(1, NUM_LAYERS):
            m_list_uniform = [int(3072 * 0.1)] * NUM_LAYERS
            m_list_uniform[layer] = int(3072 * (1 - pruning_rate))
            reordered_model.update_m_list(m_list_uniform)
            
            assert not torch.equal(og_model.encoder.layers[0].mlp.linear1.weight.data, reordered_model.encoder.layers[0].mlp.linear1.weight.data), "Loaded model should not be equal to original model"
            start_time = time.time()
            top1_acc, top5_acc = evaluate_model(reordered_model, test_loader, device)
            end_time = time.time()                            
            new_results = pd.DataFrame({
                'run': [current_run],
                'pruning_rate': [pruning_rate],
                'top1_accuracy': [top1_acc],
                'top5_accuracy': [top5_acc],
                'strategy': 'pruning per layer after .1 uniform',
                'layer': layer,
                'sample_size': 8192,
                'evaluation_time': [end_time - start_time],
                'loss_file': weight_path,
                'descending': False,
                'pruning_order': 'btf' if 'btf' in weight_path else 'ftb'
            })

            results_df = pd.concat([new_results, results_df], ignore_index=True)
            results_df.to_csv(results_file, index=False)



def iterative_eval():
    evaluate_loss_dict("NaN")


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--method", choices=["kfac", "magnitude", "random", "compare", "loss_dict", "iter", "weights", "weights_per_layer"], help="Select the method to use")
    # print("parsing args")
    args = argparser.parse_args()
    # if args.method == "kfac":
    #     kfac_sample_count_experiment()
    # elif args.method == "magnitude":
    #     magnitude_based_evaluation()
    # elif args.method == "random":
    #     for seed in [1,2,3,4,5]:
    #         get_baseline(seed=seed)
    # elif args.method == "compare":
    #     compare_mat_to_orig()
    # elif args.method == "loss_dict":
    #     for loss_dict in ["kfac_1000_samples.pth", "kfac_10000_samples.pth"]:
    #         evaluate_loss_dict(f"losses/{loss_dict}")
    # elif args.method == "iter":
    #     iterative_eval()
    # elif args.method == "weights":
    #     for weight_path in ["weights/vit_b_16_mat_pruned_per_layer_inp_grad_btf.pth", "weights/vit_b_16_mat_pruned_per_layer_inp_grad_ftb.pth", "weights/vit_b_16_mat_pruned_per_layer_param_grad_btf.pth", "weights/vit_b_16_mat_pruned_per_layer_param_grad_ftb.pth"]:
    #         evaluate_weights(weight_path)
    # elif args.method == "weights_per_layer":
    #     evaluate_layers("weights/vit_b_16_mat_pruned_per_layer_inp_grad_btf.pth")
    # else:
    #     print("Please specify a method to evaluate.")
    #     exit(1) 
    # evaluate_huge_weights("weights/vit_5120_kfac.pth")
    # evaluate_weights("weights/vit_4096_mat_grad_iter_acc.pth")
    # evaluate_weights("weights/vit_4096_mat_weights_grad_iter.pth")
    # evaluate_weights("weights/vit_5120_kfac.pth")
    # evaluate_loss_dict("losses/vit_3072_kfac_8192_samples.pth", init_vit_model(), results_file='results/evaluation_results.csv', global_thresholding=True)

    # evaluate_loss_dict("losses/vit_4096_gradient_importance_8192_samples.pth", init_vit_l_16(), results_file='results/evaluation_l_model.csv')
    # evaluate_loss_dict("losses/vit_3072_gradient_importance_8192_samples.pth", init_vit_model(), results_file='results/evaluation_results.csv', global_thresholding=True)
    # evaluate_loss_dict("losses/vit_5120_kfac_8192_samples.pth", init_vit_h_14(), results_file='results/evaluation_h_model.csv')
    # Get random baseline
    # runs = 10
    # for _ in range(runs):
        # evaluate_weights("weights/vit_3072_mat_grad_iter_acc.pth", random_reordering=True)
        # evaluate_weights("weights/vit_4096_mat_grad_iter_acc.pth", random_reordering=True)
        # evaluate_weights("weights/vit_5120_mat_grad_iter_acc.pth", random_reordering=True)
