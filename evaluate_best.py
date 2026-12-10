"""Quick evaluation: load the saved improved-network weights and test on CIFAR-10.

Usage:  python evaluate_best.py
Runs in a few seconds on CPU (no training). Prints correct/total and accuracy.
"""
import torch
import torch.nn as nn
import torchvision
from torchvision.transforms import v2

torch.set_num_threads(14)
device = torch.device("cpu")

mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)
test_tf = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean, std)])
test_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=test_tf)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)


def conv_bn(ci, co):
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1, bias=False),
        nn.BatchNorm2d(co),
        nn.ReLU(inplace=True))


class BetterNet(nn.Module):
    """6 conv layers + max pooling + fully connected, batch norm for stable deep training."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 64), conv_bn(64, 64), nn.MaxPool2d(2),
            conv_bn(64, 128), conv_bn(128, 128), nn.MaxPool2d(2),
            conv_bn(128, 256), conv_bn(256, 256), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


net = BetterNet().to(device).to(memory_format=torch.channels_last)
net.load_state_dict(torch.load('./cifar_net_best.pt', map_location='cpu', weights_only=True))
net.eval()

correct = total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device, memory_format=torch.channels_last)
        outputs = net(images)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

print(f'测试集正确数/总数: {correct}/{total}')
print(f'测试集准确率: {100 * correct / total:.2f}%')
