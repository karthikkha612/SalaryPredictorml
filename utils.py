import os
def create_output_dir(path):
    os.makedirs(path, exist_ok=True)
    print(f"✅ Directory ready: {path}")
    return path
