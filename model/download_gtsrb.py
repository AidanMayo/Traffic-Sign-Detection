from torchvision.datasets import GTSRB

train = GTSRB(root="dataset", split='train', download=True)
test = GTSRB(root="dataset", split='test', download=True)