import io
import torch
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets
from torchvision.transforms import v2
from models import DefaultNet, DIEMNet, InteractionNet, SubspaceNet


def test(model, device, loader, epoch):
    model.eval()
    
    losses = torch.empty(len(loader)).to(device)
    correct1 = torch.empty(len(loader)).to(device)
    correct5 = torch.empty(len(loader)).to(device)

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(loader):
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            output = model(data)
            loss = F.cross_entropy(output, target)

            losses[batch_idx] = loss
            _, pred = torch.topk(output, 5, dim=1)
            correct1[batch_idx] = pred[:,0].eq(target.view_as(pred[:,0])).sum()
            correct5[batch_idx] = pred.eq(target.reshape(-1, 1)).sum()

    print(f'Test  [{epoch}]\n'
          f'Top1 accuracy ({100.0*correct1.sum().item()/len(loader.dataset):5.2f}%)\n'
          f'Top5 accuracy ({100.0*correct5.sum().item()/len(loader.dataset):5.2f}%)\n'
          f'Avg loss {losses.mean().item():7.4f}\n'
          f'Top1 correct ({int(correct1.sum().item()):_})\n'
          f'Top5 correct ({int(correct5.sum().item()):_})')


# Set random reproducible seed
seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic=True

# Performance
# torch.set_float32_matmul_precision('medium')
# torch.backends.cudnn.benchmark = True

# Initialize dataset loader parameters
b_accelerate = True
if b_accelerate == True and torch.accelerator.is_available():
    device = torch.accelerator.current_accelerator()
else:
    device = torch.device("cpu")

test_kwargs = { 'batch_size': 1000 }

if b_accelerate:
    accel_kwargs = {'num_workers': 8,
                   'pin_memory': True,
                   'shuffle': True}
    test_kwargs.update(accel_kwargs)


# Initialize datasets
# https://docs.pytorch.org/vision/main/auto_examples/transforms/plot_transforms_getting_started.html
# https://docs.pytorch.org/vision/main/transforms.html

# These lists are provided by extract-img-net.py. Each archieved batch has its
# own mean and standard deviation.
m = torch.tensor([
    [0.480, 0.457, 0.407],
    [0.481, 0.457, 0.408],
    [0.481, 0.457, 0.408],
    [0.480, 0.457, 0.407],
    [0.480, 0.456, 0.407],
    [0.481, 0.457, 0.408],
    [0.481, 0.457, 0.408],
    [0.481, 0.457, 0.407],
    [0.481, 0.457, 0.408],
    [0.480, 0.457, 0.407]
])
s = torch.tensor([
    [0.260, 0.253, 0.268],
    [0.260, 0.253, 0.268],
    [0.260, 0.253, 0.268],
    [0.260, 0.253, 0.268],
    [0.260, 0.252, 0.267],
    [0.260, 0.253, 0.268],
    [0.260, 0.253, 0.268],
    [0.260, 0.253, 0.268],
    [0.260, 0.253, 0.268],
    [0.260, 0.253, 0.268]
])
transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=m.mean(dim=0), std=s.mean(dim=0))
])

imagenet32_test  = datasets.ImageFolder(root='Imagenet32/validate', transform=transform)
test_loader  = torch.utils.data.DataLoader(imagenet32_test , **test_kwargs)

# Initialize models
model = SubspaceNet()
model.load_state_dict(torch.load('models/SubspaceNet.pt', weights_only=True))
model.to(device)

# for _, (batch, target) in enumerate(test_loader):
#     print(batch[0])
#     print()
#     print(model(batch.to(device))[0])
#     break

# Test
test(model, device, test_loader, 0)
