from datasets import load_dataset, ClassLabel

# 1. Load Dataset
dataset = load_dataset("MagedSaeed/MADBase")

# 2. Get Original Training Data
train_data = dataset["train"]

# 3. Convert Label Column to ClassLabel
train_data = train_data.cast_column(
    "label",
    ClassLabel(
        num_classes=10,
        names=[str(i) for i in range(10)]
    )
)

# 4. Split Training Data into Train and Validation
split_data = train_data.train_test_split(
    test_size=0.2,
    seed=42,
    stratify_by_column="label"
)

# 5. Get New Splits
training_set = split_data["train"]
validation_set = split_data["test"]

# 6. Keep Original Test Data
testing_set = dataset["test"]

# 7. Display Dataset Sizes
print("Training Samples:", len(training_set))
print("Validation Samples:", len(validation_set))
print("Testing Samples:", len(testing_set))

# 8. Display Dataset Structure
print("\nTraining Dataset:")
print(training_set)

print("\nValidation Dataset:")
print(validation_set)

print("\nTesting Dataset:")
print(testing_set)