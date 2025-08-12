import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import os

class PatchDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.paths, self.labels = [], []
        for label, sub in enumerate(['normal','tumor']):
            folder = os.path.join(root_dir, sub)
            if not os.path.isdir(folder): continue
            for f in os.listdir(folder):
                if f.lower().endswith(('.png','.jpg','.tif')):
                    self.paths.append(os.path.join(folder,f))
                    self.labels.append(label)
        self.transform = transform

    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, self.labels[i]

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225])
])

train_ds = PatchDataset('data/train', transform=transform)
val_ds   = PatchDataset('data/val', transform=transform)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
val_loader   = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = models.resnet34(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
opt = optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(1,6):
    model.train()
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out = model(imgs)
        loss = criterion(out, labels)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(dim=1)
            correct += (preds==labels).sum().item()
            total += labels.size(0)
    print(f"Epoch {epoch} val acc {correct/total:.4f}")
