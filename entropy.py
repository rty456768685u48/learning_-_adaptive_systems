import math
from collections import Counter

# Function to compute entropy
def entropy(data):
    total = len(data)
    counts = Counter(data)
    
    ent = 0
    for count in counts.values():
        p = count / total
        ent -= p * math.log2(p)
    return ent

# Function to compute information gain
def information_gain(dataset, feature_index, target_index):
    total_entropy = entropy([row[target_index] for row in dataset])
    
    # Group data by feature values
    feature_values = {}
    for row in dataset:
        key = row[feature_index]
        feature_values.setdefault(key, []).append(row)
    
    weighted_entropy = 0
    total = len(dataset)
    
    for subset in feature_values.values():
        prob = len(subset) / total
        subset_entropy = entropy([row[target_index] for row in subset])
        weighted_entropy += prob * subset_entropy
    
    return total_entropy - weighted_entropy

# Example dataset (simplified)
dataset = [
    ['Sunny','Hot','High','Weak','No'],
    ['Sunny','Hot','High','Strong','No'],
    ['Overcast','Hot','High','Weak','Yes'],
    ['Rain','Mild','High','Weak','Yes'],
    # Add remaining rows...
]

# Feature indices
features = ['Outlook', 'Temperature', 'Humidity', 'Wind']

# Compute IG for each feature
for i, feature in enumerate(features):
    ig = information_gain(dataset, i, 4)
    print(f"{feature}: {ig}")