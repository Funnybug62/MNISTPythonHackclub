from datasets import load_dataset
import os

ds = load_dataset("ylecun/mnist")
print(ds)

train_data = ds["train"]
test_data = ds["test"]

print(train_data[0]["image"])
print(train_data[0]["label"])
ds.save_to_disk("mnist_dataset")

for split in ["train", "test"]:
    for idx, item in enumerate(ds[split]):
        img = item["image"]
        label = item["label"]
        
        # Create directory for the specific digit label
        out_dir = os.path.join("mnist_images", split, str(label))
        os.makedirs(out_dir, exist_ok=True)
        
        # Save the PIL image as a PNG file
        img.save(os.path.join(out_dir, f"{idx}.png"))