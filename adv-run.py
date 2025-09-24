import io
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, ExponentialLR, CyclicLR
from torch.amp import GradScaler
from torchvision import datasets
from torchvision.transforms import v2
from models import DefaultNet, DIEMNet, InteractionNet, SubspaceNet

# https://docs.pytorch.org/docs/stable//tensorboard.html
# https://docs.pytorch.org/tutorials/intermediate/tensorboard_tutorial.html
from torch.utils.tensorboard import SummaryWriter


# https://github.com/ndb796/Pytorch-Adversarial-Training-CIFAR/blob/master/pgd_adversarial_training.py
class LinfPGDAttack(object):
    def __init__(self, model, epsilon=0.01, max_iter=10):
        self.model = model
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.alpha = 0.00784

    def perturb(self, x_natural, y):
        x = x_natural.detach()
        x = x + torch.zeros_like(x).uniform_(-self.epsilon, self.epsilon)
        for i in range(self.max_iter):
            x.requires_grad_()
            with torch.enable_grad():
                logits = self.model(x)
                loss = F.cross_entropy(logits, y)
            grad = torch.autograd.grad(loss, [x])[0]
            x = x.detach() + self.alpha * torch.sign(grad.detach())
            x = torch.min(torch.max(x, x_natural - self.epsilon), x_natural + self.epsilon)
            x = torch.clamp(x, 0, 1)
        return x


def train(model, scaler, device, loader, adversary, optimizer, scheduler, epoch):
    model.train()

    losses = torch.empty(len(loader)).to(device)
    correct1 = torch.empty(len(loader)).to(device)
    correct5 = torch.empty(len(loader)).to(device)

    step = epoch * len(loader.dataset)
    
    for batch_idx, (data, target) in enumerate(loader):
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)

        adv = adversary.perturb(data, target)

        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            output = model(adv)
            loss = F.cross_entropy(output, target)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            losses[batch_idx] = loss
            _, pred = torch.topk(output, 5, dim=1)
            correct1[batch_idx] = pred[:,0].eq(target.view_as(pred[:,0])).sum()
            correct5[batch_idx] = pred.eq(target.reshape(-1, 1)).sum()

            writer.add_scalar('Loss/train', loss, step)
            writer.add_scalar('Accuracy1/train', correct1[batch_idx] / target.size(0), step)
            writer.add_scalar('Accuracy5/train', correct5[batch_idx] / target.size(0), step)

            step += target.size(0)
        
    print(f'Train [{epoch}] '
          f'Adversarial top1 accuracy ({100.0*correct1.sum().item()/len(loader.dataset):5.2f}%), '
          f'Adversarial top5 accuracy ({100.0*correct5.sum().item()/len(loader.dataset):5.2f}%), '
          f'Adversarial avg loss {losses.mean().item():7.4f}')


def test(model, device, loader, adversary, epoch):
    model.eval()
    
    clean_losses = torch.empty(len(loader)).to(device)
    clean_correct1 = torch.empty(len(loader)).to(device)
    clean_correct5 = torch.empty(len(loader)).to(device)

    adv_losses = torch.empty(len(loader)).to(device)
    adv_correct1 = torch.empty(len(loader)).to(device)
    adv_correct5 = torch.empty(len(loader)).to(device)

    step = epoch * len(loader.dataset)

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(loader):
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            output = model(data)
            loss = F.cross_entropy(output, target)

            clean_losses[batch_idx] = loss
            _, pred = torch.topk(output, 5, dim=1)
            clean_correct1[batch_idx] = pred[:,0].eq(target.view_as(pred[:,0])).sum()
            clean_correct5[batch_idx] = pred.eq(target.reshape(-1, 1)).sum()

            writer.add_scalar('Loss/clean_test', loss, step)
            writer.add_scalar('Accuracy1/clean_test', clean_correct1[batch_idx] / target.size(0), step)
            writer.add_scalar('Accuracy5/clean_test', clean_correct5[batch_idx] / target.size(0), step)


            adv = adversary.perturb(data, target)
            output = model(adv)
            loss = F.cross_entropy(output, target)

            adv_losses[batch_idx] = loss
            _, pred = torch.topk(output, 5, dim=1)
            adv_correct1[batch_idx] = pred[:,0].eq(target.view_as(pred[:,0])).sum()
            adv_correct5[batch_idx] = pred.eq(target.reshape(-1, 1)).sum()

            writer.add_scalar('Loss/adv_test', loss, step)
            writer.add_scalar('Accuracy1/adv_test', adv_correct1[batch_idx] / target.size(0), step)
            writer.add_scalar('Accuracy5/adv_test', adv_correct5[batch_idx] / target.size(0), step)

            step += target.size(0)

    print(f'Test  [{epoch}] '
          f'Clean top1 accuracy ({100.0*clean_correct1.sum().item()/len(loader.dataset):5.2f}%), '
          f'Clean top5 accuracy ({100.0*clean_correct5.sum().item()/len(loader.dataset):5.2f}%), '
          f'Clean avg loss {clean_losses.mean().item():7.4f}')

    print(f'Test  [{epoch}] '
          f'Adversarial top1 accuracy ({100.0*adv_correct1.sum().item()/len(loader.dataset):5.2f}%), '
          f'Adversarial top5 accuracy ({100.0*adv_correct5.sum().item()/len(loader.dataset):5.2f}%), '
          f'Adversarial avg loss {adv_losses.mean().item():7.4f}')


# Set random reproducible seed
seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic=True

# Performance
# torch.set_float32_matmul_precision('high')
torch.set_float32_matmul_precision('medium')
torch.backends.cudnn.benchmark = True

# Initialize dataset loader parameters
b_accelerate = False
if torch.accelerator.is_available():
    device = torch.accelerator.current_accelerator()
    b_accelerate = True
else:
    device = torch.device("cpu")

train_kwargs = { 'batch_size': 128 }
test_kwargs = { 'batch_size': 1000 }

if b_accelerate:
    accel_kwargs = {'num_workers': 8,
                   'pin_memory': True,
                   'shuffle': True}
    train_kwargs.update(accel_kwargs)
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

imagenet32_train = datasets.ImageFolder(root='Imagenet32/train'   , transform=transform)
imagenet32_test  = datasets.ImageFolder(root='Imagenet32/validate', transform=transform)
train_loader = torch.utils.data.DataLoader(imagenet32_train, **train_kwargs)
test_loader  = torch.utils.data.DataLoader(imagenet32_test , **test_kwargs)

# Initialize models
model = SubspaceNet()
model.load_state_dict(torch.load('models/SubspaceNet.pt', weights_only=True))
model = model.to(device)
adversary = LinfPGDAttack(model, epsilon=0.1, max_iter=10)

optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.001)
# scheduler = ExponentialLR(optimizer, gamma=0.1)
scheduler = CyclicLR(optimizer, base_lr=1e-8, max_lr=1e-4)
scaler = GradScaler('cuda')

writer = SummaryWriter(comment=f'_ADV-PGD_{model.__class__.__name__}')
# writer = SummaryWriter('tmp', comment=f'_{model.__class__.__name__}')

# Print infos
def print_to_string(*args, **kwargs):
    with io.StringIO() as output:
        print(*args, file=output, **kwargs)
        return output.getvalue()

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

summary = """#Summary of Adversarial {}
Random seed: {}

Number of classes: {:_}
Number of training samples: {:_}
Number of testing samples: {:_}

Number of trainable params: {:_}
Optimizer: {}
Scheduler: {}
Training batch size: {}
Testing batch size: {}
Number of workers: {}
Is memory pinned: {}
Are samples shuffled: {}
""".format(
    model.__class__.__name__,
    seed,
    len(imagenet32_train.classes),
    len(imagenet32_train),
    len(imagenet32_test),
    total_params,
    print_to_string(optimizer),
    scheduler.__class__.__name__,
    train_kwargs['batch_size'],
    test_kwargs['batch_size'],
    train_kwargs['num_workers'],
    train_kwargs['pin_memory'],
    train_kwargs['shuffle'])

writer.add_text('summary', summary)

print(f'Total trainable parameters of {model.__class__.__name__}: {total_params:_}')
print(f'Number of samples in Imagenet32_train: {len(imagenet32_train):_}')
print(f'Number of classes in Imagenet32_train: {len(imagenet32_train.classes)}')
print(f'Number of samples in Imagenet32_test:  {len(imagenet32_test):_}')
print(f'Number of classes in Imagenet32_test:  {len(imagenet32_test.classes)}\n')

# Train
for epoch in range(5):
    train(model, scaler, device, train_loader, adversary, optimizer, scheduler, epoch)
    test(model, device, test_loader, adversary, epoch)

    scheduler.step()

# https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
# Save the model
path = 'models/' + model.__class__.__name__ + '.adversarial.pt'
# path = 'models/' + model.__class__.__name__ + '.pt.tmp'
torch.save(model.state_dict(), path)
