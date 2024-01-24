import torch
import torch.nn as nn


# Define a simple neural network with two fully connected layers
class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(10, 5)  # First layer: 10 input features, 5 output features
        self.fc2 = nn.Linear(5, 3)  # Second layer: 5 input features, 3 output features

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        return x


# Initialize the network
net = SimpleNet()

# Print original weights
print("Original weights of fc1:\n", net.fc1.weight.data)
print("Original weights of fc2:\n", net.fc2.weight.data)


# Function to reorder weights in the first layer and adjust the second layer accordingly
def reorder_weights(net):
    with torch.no_grad():
        # Reorder weights in the first layer based on their magnitude
        magnitudes = torch.abs(net.fc1.weight.data)
        sorted_indices = torch.argsort(magnitudes, dim=1, descending=True)
        reordered_weights_fc1 = torch.clone(net.fc1.weight.data)
        for i in range(magnitudes.shape[0]):
            reordered_weights_fc1[i] = net.fc1.weight.data[i][sorted_indices[i]]
        net.fc1.weight.data = reordered_weights_fc1

        # Adjust the second layer's weights to maintain the relationships
        reordered_weights_fc2 = torch.clone(net.fc2.weight.data)
        for i in range(sorted_indices.shape[0]):  # For each output neuron of fc1
            original_indices = sorted_indices[i]
            for j in range(
                original_indices.size(0)
            ):  # For each input connection of fc2
                new_index = torch.where(sorted_indices[i] == j)[0]
                if new_index.size(0) > 0:
                    reordered_weights_fc2[:, i] = net.fc2.weight.data[:, new_index]
        net.fc2.weight.data = reordered_weights_fc2


# Reorder the weights and adjust the second layer
reorder_weights(net)

# Print reordered weights
print("\nReordered weights of fc1:\n", net.fc1.weight.data)
print("Adjusted weights of fc2:\n", net.fc2.weight.data)
