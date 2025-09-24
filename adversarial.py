import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets
from torchvision.transforms import v2
from torch.utils.tensorboard import SummaryWriter

from models import DefaultNet, DIEMNet, InteractionNet, SubspaceNet

from art.attacks.evasion import FastGradientMethod
from art.attacks.evasion import ProjectedGradientDescent
from art.attacks.evasion import CarliniL2Method
from art.attacks.evasion import DeepFool
# from art.attacks.evasion import BoundaryAttack
from art.attacks.evasion import SquareAttack
from art.estimators.classification import PyTorchClassifier


seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic=True


# Means values of data provided by extract-imagenet.py
m = torch.tensor([0.4806, 0.4569, 0.4075])
s = torch.tensor([0.2600, 0.2529, 0.2679])

transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=m, std=s)
])

# test_kwargs = { 'batch_size': 1000, 'shuffle': True }
test_kwargs = { 'batch_size': 1000, 'shuffle': False }

imagenet32_test  = datasets.ImageFolder(root='Imagenet32/validate', transform=transform)
test_loader  = torch.utils.data.DataLoader(imagenet32_test , **test_kwargs)

x_list = []
y_list = []
for _, (batch, target) in enumerate(test_loader):
    x_list.append(batch.numpy())
    y_list.append(target.numpy())

x = np.vstack(x_list)
y = np.concatenate(y_list)
# x = np.vstack(x_list)[:50_000:50]
# y = np.concatenate(y_list)[:50_000:50]

loss_fn = torch.nn.CrossEntropyLoss()

model = DefaultNet()
model.load_state_dict(torch.load('models/DefaultNet.pt', weights_only=True))
classifier_default = PyTorchClassifier(
    model=model,
    loss=loss_fn,
    input_shape=(3, 32, 32),
    nb_classes=1000,
    clip_values=(-1000.0,1000.0),
)

model = DIEMNet()
model.load_state_dict(torch.load('models/DIEMNet.pt', weights_only=True))
classifier_diem = PyTorchClassifier(
    model=model,
    loss=loss_fn,
    input_shape=(3, 32, 32),
    nb_classes=1000,
    clip_values=(-1000.0,1000.0),
)

model = InteractionNet()
model.load_state_dict(torch.load('models/InteractionNet.pt', weights_only=True))
classifier_interaction = PyTorchClassifier(
    model=model,
    loss=loss_fn,
    input_shape=(3, 32, 32),
    nb_classes=1000,
    clip_values=(-1000.0,1000.0),
)

model = SubspaceNet()
model.load_state_dict(torch.load('models/SubspaceNet.pt', weights_only=True))
classifier_subspace = PyTorchClassifier(
    model=model,
    loss=loss_fn,
    input_shape=(3, 32, 32),
    nb_classes=1000,
    clip_values=(-1000.0,1000.0),
)

classifiers = [
    classifier_default,
    classifier_diem,
    classifier_interaction,
    classifier_subspace
]

for generator in classifiers:
    # strengths = [1e-4, ..., 1e-1]
    # strengths = np.linspace(1e-4, 1e-1, num=101)
    # strengths = np.linspace(1e-4, 1e-1, num=20)
    # strengths = np.linspace(1, 20, num=3)
    # strengths = np.linspace(1e-3, 1.0, num=3)
    # strengths = np.linspace(1e-2, 1.0, num=3)
    strengths = np.linspace(1e-2, 5e-1, num=10)

    generator_name = generator._model._model.__class__.__name__
    # writer = SummaryWriter(comment=f'_FGSM_{generator_name}')
    # writer = SummaryWriter(comment=f'_PGD_{generator_name}')
    # writer = SummaryWriter(comment=f'_Carlini_{generator_name}')
    # writer = SummaryWriter(comment=f'_DeepFool_{generator_name}')
    writer = SummaryWriter(comment=f'_Square_{generator_name}')

    for i, s in enumerate(strengths):
        # attack = FastGradientMethod(estimator=generator, eps=s)
        # attack = ProjectedGradientDescent(estimator=generator, eps=s, max_iter=10, batch_size=128)
        # attack = CarliniL2Method(
        #     classifier=generator, confidence=s, binary_search_steps=10,
        #     max_iter=10, batch_size=1)
        # attack = DeepFool(classifier=generator, max_iter=10, epsilon=s, batch_size=64)
        attack = SquareAttack(estimator=generator, eps=s)

        x_adv = attack.generate(x=x)

        accuracy1s = { }
        accuracy5s = { }

        for classifier in classifiers:
            classifier_name = classifier._model._model.__class__.__name__

            output = classifier.predict(x_adv)
            _, pred = torch.topk(torch.from_numpy(output), 5, dim=1)
            target = torch.from_numpy(y)
            correct1 = pred[:,0].eq(target.view_as(pred[:,0])).sum().item()
            correct5 = pred.eq(target.reshape(-1, 1)).sum().item()

            if classifier_name == generator_name:
                print(f'[{classifier_name}] '
                      f'Strength of {attack.__class__.__name__} attack {s:6.4f}, '
                      f'Top1 accuracy ({100.0*correct1/len(y):5.2f}%), '
                      f'Top5 accuracy ({100.0*correct5/len(y):5.2f}%)')
            
            accuracy1s[classifier_name] = correct1 / len(y)            
            accuracy5s[classifier_name] = correct5 / len(y)            

        writer.add_scalars(f'Accuracy1', accuracy1s, i)
        writer.add_scalars(f'Accuracy5', accuracy5s, i)

