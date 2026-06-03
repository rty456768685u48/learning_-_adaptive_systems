import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

class SystematicMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, dropout_rate=0.2):
        """
        A Systematic Multilayer Perceptron designed for structured feature learning.
        
        Args:
            input_dim (int): Number of input features.
            hidden_dims (list of int): Sizes of the hidden layers. 
                                      Example: [128, 64, 32] creates an expansion -> bottleneck structure.
            output_dim (int): Number of output classes or target values.
            dropout_rate (float): Probability of a neuron being zeroed out for regularization.
        """
        super(SystematicMLP, self).__init__()
        
        layers = []
        current_dim = input_dim
        
        # Iteratively build layers with explicit feature normalization and activation
        for i, h_dim in enumerate(hidden_dims):
            # 1. Linear Transformation
            layers.append(nn.Linear(current_dim, h_dim))
            
            # 2. Batch Normalization (stabilizes feature distributions across mini-batches)
            layers.append(nn.BatchNorm1d(h_dim))
            
            # 3. Non-linear Activation (allows learning complex feature combinations)
            layers.append(nn.ReLU())
            
            # 4. Dropout (forces redundant feature representation and prevents co-adaptation)
            layers.append(nn.Dropout(p=dropout_rate))
            
            current_dim = h_dim
            
        # Final Task-Specific Mapping Layer
        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(current_dim, output_dim)
        
    def forward(self, x):
        # Systematically extract abstract features
        features = self.feature_extractor(x)
        # Map features to the output space
        out = self.classifier(features)
        return out

    def extract_features(self, x, layer_index):
        """
        Helper method to inspect what features the network has learned 
        at a specific depth.
        """
        block_size = 4 # Each 'block' consists of Linear, BatchNorm, ReLU, Dropout
        stop_point = (layer_index + 1) * block_size
        
        with torch.no_grad():
            intermediate_extractor = self.feature_extractor[:stop_point]
            return intermediate_extractor(x)
        
# 1. Generate Synthetic Data (1000 samples, 20 features, 3 classes)
X_dummy = torch.randn(1000, 20)
y_dummy = torch.randint(0, 3, (1000,))

dataset = TensorDataset(X_dummy, y_dummy)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# 2. Initialize the Model
# Structure: 20 (Input) -> 64 (Expansion) -> 32 (Bottleneck) -> 16 (Abstraction) -> 3 (Output)
model = SystematicMLP(input_dim=20, hidden_dims=[64, 32, 16], output_dim=3, dropout_rate=0.1)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4) # AdamW enforces weight decay systematically

# 3. Training Loop
model.train()
for epoch in range(10):
    total_loss = 0.0
    for batch_X, batch_y in dataloader:
        optimizer.zero_grad()
        
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    print(f"Epoch {epoch+1}/10 | Loss: {total_loss/len(dataloader):.4f}")

# 4. Feature Inspection Example
model.eval()
sample_data = X_dummy[:5]

print("\n--- Feature Inspection ---")
print(f"Original Input Shape: {sample_data.shape}")

# Extract features from the first hidden block (Layer 0)
low_level_features = model.extract_features(sample_data, layer_index=0)
print(f"Low-level Features Shape (Layer 1 Expansion): {low_level_features.shape}")

# Extract features from the final hidden block (Layer 2)
high_level_features = model.extract_features(sample_data, layer_index=2)
print(f"High-level Features Shape (Layer 3 Bottleneck): {high_level_features.shape}")