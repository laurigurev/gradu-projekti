from dataclasses import dataclass
from zipfile import ZipFile
import pickle
import numpy as np
from pathlib import Path
from PIL import Image


# Define important files
MAP = 'map_clsloc.txt'
ZIP = 'Imagenet32_train.zip'
DIM = 32
OUT = 'Imagenet32/train/'

# Load identifiers, indexes and labels
@dataclass
class Label:
    id : str
    name : str

labels = {}
with open(MAP) as file:
    for line in file:
        tok = line.split()
        labels[int(tok[1])] = Label(tok[0], tok[2].replace('_', ' '))

# Create subfolders for each label
for key, value in labels.items():
    # path = OUT + value.id
    # os.mkdir(path)
    path = Path(OUT + value.id)
    path.mkdir(parents=True, exist_ok=True)

# Initialize log file
with open('extract.txt', 'w') as out_file:
    out_file.write(f'Input file: {ZIP}\n')
    out_file.write(f'Output path: {OUT}\n')

# Process archives
counter = 0
with ZipFile(ZIP) as zf:
    for file_name in zf.namelist():
        with zf.open(file_name, 'r') as file:
            temp = pickle.load(file)

            # Reformat image channels such that a simple reshape(...) works
            X = temp['data']
            X = np.dstack((X[:, :DIM*DIM], X[:, DIM*DIM:2*DIM*DIM], X[:, 2*DIM*DIM:]))
            X = X.reshape((X.shape[0], DIM, DIM, 3))

            # Calculate important information and save it for later use
            mean = X.mean(axis=(0, 1, 2)) / 255.0
            std = X.std(axis=(0, 1, 2)) / 255.0
            print(f'{file_name}, {X.shape[0]} samples\nmean {mean}\nstd {std}')

            with open('extract.txt', 'a') as out_file:
                out_file.write(f'\nbatch: {file_name}, {X.shape[0]} samples\nmean {mean}\nstd {std}')

            # Save data as PNG images
            for i, x in zip(range(X.shape[0]), X):
                path = OUT + labels[temp['labels'][i]].id + '/' + str(counter) + '.png'
                img = Image.fromarray(x, mode='RGB')
                img.save(path)
                counter += 1
