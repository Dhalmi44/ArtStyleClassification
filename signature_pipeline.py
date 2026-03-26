import os

dataset = r"C:\art\signature_dataset"

for img in os.listdir(dataset):

    # remove file extension
    name = os.path.splitext(img)[0]

    # split by "_"
    parts = name.split("_")
    artist_name = " ".join(parts[:-1])

    # remove last number

    print("Image:", img)
    print("Artist:", artist_name)
    print("--------------------")
