# Add the project root to the python path
from vit_surgeon.pruner import Pruner
from vit_surgeon.utils import inv
from utils.curvature import KFAC
from collections import defaultdict
import torch

def calculate_loss(curvature, mods):
    damp_g = 0.01
    damp_a = 0.01
    losses = defaultdict(dict)

    for layer_i, mod in enumerate(mods):
        if layer_i % 2 == 1:
            structure = 'column'
        else:
            structure = 'row'
        print(f"Computing {structure} losses for layer {layer_i + 1} / {len(mods)}.")
        print(curvature[mod])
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
    hidden_dim = mods[0].weight.shape[0]
    print(f"Hidden dim: {hidden_dim}")
    for key in losses.keys():
        losses[key]['joint'] = 0
        for k, v in losses[key].items():
            losses[key]['joint'] += v[:hidden_dim] # omit the bias
    return losses



if __name__ == '__main__':
    curvature = torch.load('binaries/curvature_train_10000_samples.pth')
    mods = curvature.to_hook
    losses = calculate_loss(curvature, mods)
    print(f"Shape of losses: {losses['FF_0']['joint'].shape}")
    torch.save(losses, "losses/vit_4096_kfac_8092_samples.pth")

