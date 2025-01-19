import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# Load the dataset
file_path = 'dataset/saddle_dataset.csv'
data = pd.read_csv(file_path)

# Inspect the dataset
print("Dataset Head:")
print(data.head())

# Separate input features and output
inputs = data.iloc[:, :-1]  # Assuming the last column is the output
outputs = data.iloc[:, -1]  # Assuming the last column is the output variable

dummies = inputs

# Calculate variance for each column in the dummy DataFrame
dummy_vars = dummies.var()

# Drop columns where 'High_Var_Flag' is 1
columns_to_drop = dummy_vars[dummy_vars < 20].index.tolist()
dummies_filtered = dummies.drop(columns=columns_to_drop)

# Display the updated dummy DataFrame
print("Filtered Dummy DataFrame:")
print(dummies_filtered.head())
