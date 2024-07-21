import torch
import torch.nn as nn
from models.vit_b_16 import VisionTransformer
from models.vit_h_14 import init_vit_h_14
from models.vit_l_16 import init_vit_l_16
from utils.kfac import init_vit_model
import time
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from ptflops import get_model_complexity_info
import torch._dynamo
import os


def load_dummy_data(image_size):
    inputs = torch.randn(1, 3, image_size, image_size)
    targets = torch.randint(0, 1000, (1,)) 
    dataset = TensorDataset(inputs, targets)
    loader = DataLoader(dataset, batch_size=1)
    return loader

def average_profiler_results(profiler_outputs):
    avg_time = sum(profiler_outputs) / len(profiler_outputs)
    return avg_time

def measure_latency(model, data_loader, device, runs=5, compile_mode='reduce_overhead', dynamic=False):
    print("Compiling model...")
    torch._dynamo.reset()
    compiled_model = torch.compile(model, mode="reduce-overhead")
    latencies = []
    model.eval()
    with torch.no_grad():
        for i in range(runs + 1):
            if i == 0:
                # Warm-up run for compiler
                for inputs, _ in data_loader:
                    inputs = inputs.to(device)
                    _ = compiled_model(inputs)
                continue
            
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for inputs, _ in data_loader:
                inputs = inputs.to(device)
                _ = compiled_model(inputs)
            end.record()
            torch.cuda.synchronize()        
            latencies.append((start.elapsed_time(end) * 1e-3))
    return average_profiler_results(latencies)

def measure_flops(model, img_size):
    macs, params = get_model_complexity_info(model, (3, img_size, img_size), as_strings=False, print_per_layer_stat=False)
    return macs

def measure_activation_memory(model, data_loader, device):
    activation_sizes = []

    def forward_hook(module, input, output):
        activation_sizes.append(output.element_size() * output.nelement())

    hooks = []
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            hooks.append(layer.register_forward_hook(forward_hook))

    model.eval()
    with torch.no_grad():
        for inputs, _ in data_loader:
            inputs = inputs.to(device)
            _ = model(inputs)
            break  # Only need one forward pass

    for hook in hooks:
        hook.remove()

    total_activation_memory = sum(activation_sizes) / 1024 ** 2  # Convert to MB
    return total_activation_memory

if __name__ == '__main__':
    models = {
        'vit_b_16': (init_vit_model(), 224),
        'vit_l_16': (init_vit_l_16(), 224),
        'vit_h_14': (init_vit_h_14(), 518),
    }
    pruning_rates = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    results_df = pd.DataFrame(columns=['Model', 'Pruning Rate', 'Latency (ms)', 'FLOPs', 'Activation Memory (MB)'])
    runs_per_config = 50  # Number of runs per configuration for averaging

    results_list = []
    results_file = 'results/model_performance_metrics.csv'
    try:
        results_df = pd.read_csv(results_file)
    except FileNotFoundError:
        results_df = pd.DataFrame(columns=['Model', 'Pruning Rate', 'Latency (ms)', 'FLOPs', 'Activation Memory (MB)', 'Dynamic', 'Compile Mode', 'Speedup (%)', 'Memory Reduction (%)'])

    for model_name, (model, img_size) in models.items():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        test_loader = load_dummy_data(img_size)
        mlp_dim = model.encoder.layers[0].mlp.linear1.weight.shape[0]
        num_layers = len(model.encoder.layers)
        for pruning_rate in pruning_rates:
            for dynamic in [False, True]:
                for compile_mode in ['reduce-overhead', 'default', 'max-autotune']:
                    m_list_uniform = [int(mlp_dim * (1 - pruning_rate))] * num_layers
                    model.update_m_list(m_list_uniform)            

                    # print("Measuring FLOPs...")
                    # flops = measure_flops(model, img_size)
                    # print(f"FLOPs for {model_name} with pruning rate {pruning_rate}: {flops}")
                    flops = None

                    print("Measuring activation memory...")
                    activation_memory = measure_activation_memory(model, test_loader, device)
                    print(f"Activation memory for {model_name} with pruning rate {pruning_rate}: {activation_memory} MB")
                    
                    print("Measuring latency...")
                    latency = measure_latency(model, test_loader, device, runs_per_config, compile_mode, dynamic)
                    print(f"Latency for {model_name} with pruning rate {pruning_rate}: {latency} ms")

                    if pruning_rate == 0.0:
                        baseline_latency = latency
                        baseline_activation_memory = activation_memory

                    speedup = 100 * (baseline_latency - latency) / baseline_latency if baseline_latency else 0
                    memory_reduction = 100 * (baseline_activation_memory - activation_memory) / baseline_activation_memory if baseline_activation_memory else 0

                    # Round to 2 decimal places
                    speedup = round(speedup, 2)
                    memory_reduction = round(memory_reduction, 2)

                    results_list.append({
                        'Model': model_name,
                        'Pruning Rate': pruning_rate,
                        'Latency (ms)': latency,
                        'FLOPs': flops,
                        'Activation Memory (MB)': activation_memory,
                        'Compile Mode': compile_mode,
                        'Dynamic': dynamic,
                        'Speedup (%)': speedup,
                        'Memory Reduction (%)': memory_reduction
                    })
                    # Save results to a CSV file
                    results_df = pd.DataFrame(results_list)
                    # Add speedup and memory reduction column in percentages for same models
                    
                    results_df.to_csv('results/model_performance_metrics.csv', index=False)
    print(results_df)
