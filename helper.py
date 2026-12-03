from datasets import load_dataset
import os

ds = load_dataset("ylecun/mnist") # hugging face dataset

for split in ["train", "test"]:
    for idx, item in enumerate(ds[split]):
        img = item["image"]          
        label = item["label"]      
        out_dir = os.path.join("mnist_images", split, str(label))
        os.makedirs(out_dir, exist_ok=True)
        img.save(os.path.join(out_dir, f"{idx}.png")) 