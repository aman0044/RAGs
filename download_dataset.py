from datasets import load_dataset

target_folder = "./data/NikolaiSachok-strata-insurance-corpus"

# Download and load the dataset
dataset = load_dataset("NikolaiSachok/strata-insurance-corpus",cache_dir=target_folder)

# View the structure of the dataset
print(dataset)
# 2. View the first sample of the dataset
# Replace 'train' with the actual split name if your dataset uses 'test' or 'validation'
first_sample = dataset['train'][0]

# 3. Print the sample
print(first_sample)