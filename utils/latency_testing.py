import torch
import torch.nn as nn
from models.vit_b_16 import VisionTransformer
from models.vit_h_14 import init_vit_h_14
from models.vit_l_16 import init_vit_l_16
from utils.kfac import init_vit_model
import time
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

# Dummy dataset loading function
def load_dummy_data(image_size):
    # Generate random data for a single example (batch size = 1)
    inputs = torch.randn(1, 3, image_size, image_size)
    targets = torch.randint(0, 1000, (1,))  # Assuming 1000 classes
    dataset = TensorDataset(inputs, targets)
    loader = DataLoader(dataset, batch_size=1)
    return loader

def average_profiler_results(profiler_outputs):
    # Compute the average time across runs
    avg_time = sum(profiler_outputs) / len(profiler_outputs)
    return avg_time

if __name__ == '__main__':
    models = {
        'vit_b_16': (init_vit_model(), 224),
        'vit_h_14': (init_vit_h_14(), 518),
        'vit_l_16': (init_vit_l_16(), 224)
    }
    pruning_rates = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    results_df = pd.DataFrame()
    runs_per_config = 5  # Number of runs per configuration for averaging

    for model_name, (model, img_size) in models.items():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        test_loader = load_dummy_data(img_size)
        mlp_dim = model.encoder.layers[0].mlp.linear1.weight.shape[0]
        num_layers = len(model.encoder.layers)

        for pruning_rate in pruning_rates:
            m_list_uniform = [int(mlp_dim * (1 - pruning_rate))] * num_layers
            model.update_m_list(m_list_uniform)
            # compiled_model = torch.compile(model)
            profiler_details = []

            for _ in range(runs_per_config):
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA
                    ],
                    record_shapes=True,
                    profile_memory=True,
                    with_stack=True,
                    with_flops=True
                ) as prof:
                    for inputs, labels in test_loader:
                        inputs, labels = inputs.to(device), labels.to(device)
                        outputs = model(inputs)
                        
            print(prof.key_averages().table(
                sort_by="self_cuda_time_total", row_limit=10))

                # for avg in prof.key_averages():
                #     profiler_details.append({
                #         'op_name': avg.key,
                #         'self_cpu_time_total': avg.self_cpu_time_total,
                #         'self_cuda_time_total': avg.self_cuda_time_total,
                #         'input_shapes': avg.input_shapes,
                #         'cpu_memory_usage': avg.cpu_memory_usage,
                #         'cuda_memory_usage': avg.cuda_memory_usage,
                #         'self_flops': avg.self_flops
                #     })

            # Aggregate and calculate mean of collected details
    #         df = pd.DataFrame(profiler_details)
    #         mean_profiler_details = df.groupby('op_name').mean().reset_index()

    #         # Save the mean of each op to a separate row in the main results dataframe
    #         for _, row in mean_profiler_details.iterrows():
    #             row_dict = row.to_dict()
    #             row_dict.update({
    #                 'model': model_name,
    #                 'pruning_rate': pruning_rate,
    #                 'device': str(device)
    #             })
    #             results_df = results_df.append(row_dict, ignore_index=True)
    
    # results_df.to_csv('profiling_detailed_results.csv', index=False)