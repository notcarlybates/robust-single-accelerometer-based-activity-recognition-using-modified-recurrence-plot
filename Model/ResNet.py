
# coding: utf-8

# In[1]:


import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import numpy as np
import torch.utils.data as data
from PIL import Image
from sklearn.metrics import confusion_matrix
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
# get_ipython().magic('matplotlib inline')
import time
import os
import copy

# Device detection
if torch.cuda.is_available():
    device = torch.device('cuda')
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print('Using device:', device)

BASEDIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMGDIR = os.path.join(BASEDIR, 'Datasets', 'Data Visualization', 'MotionData_modifiedRP')
MODELDIR = os.path.join(IMGDIR, 'models')
os.makedirs(MODELDIR, exist_ok=True)


# In[2]:


def build_file_list(split):
    """Scan a split directory and return relative file paths, labels, and class names."""
    split_dir = os.path.join(IMGDIR, split)
    classes = sorted([c for c in os.listdir(split_dir)
                      if os.path.isdir(os.path.join(split_dir, c))])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    files, labels = [], []
    for cls in classes:
        cls_dir = os.path.join(split_dir, cls)
        for img in sorted(os.listdir(cls_dir)):
            if img.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                files.append(os.path.join(cls, img))
                labels.append(class_to_idx[cls])
    return np.array(files), np.array(labels), classes


class ADL(data.Dataset):
    def __init__(self, split):
        self.split = split
        self.files, self.labels, self.classes = build_file_list(split)

    def __getitem__(self, idx):
        img_path = os.path.join(IMGDIR, self.split, self.files[idx])
        input_img = np.asarray(Image.open(img_path).convert('RGB'))
        input_img = input_img.astype(np.float32) / 255.0
        input_img = input_img.transpose((2, 0, 1))
        target = self.labels[idx]
        return input_img, target

    def __len__(self):
        return len(self.files)


# In[3]:


batchsize = 10
nThreads = 2
train_dataset = ADL('train')
val_dataset = ADL('val')
train_loader = torch.utils.data.DataLoader(
      train_dataset,
      batch_size = batchsize,
      shuffle = True,
      num_workers = int(nThreads))


# In[4]:


class Residual(nn.Module):
    def __init__(self, numIn, numOut, stride = 1):
        super(Residual, self).__init__()
        self.numIn = numIn
        self.numOut = numOut
        self.stride = stride
        self.conv1 = nn.Conv2d(self.numIn, self.numOut, bias = False, kernel_size = 3,stride = self.stride,padding = 1)
        self.bn1 = nn.BatchNorm2d(self.numOut)
        self.relu = nn.ReLU(inplace = True)
        self.conv2 = nn.Conv2d(self.numOut, self.numOut, bias = False, kernel_size = 3, stride = self.stride, padding = 1)
        self.bn2 = nn.BatchNorm2d(self.numOut)

        if self.numIn != self.numOut:
            self.conv4 = nn.Conv2d(self.numIn, self.numOut, bias = True, kernel_size = 1)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        if self.numIn != self.numOut:
            residual = self.conv4(x)

        return out + residual

class FSNet(nn.Module):
    def __init__(self,nOut):
        super(FSNet, self).__init__()
        self.nOut = nOut
        self.conv1 = nn.Conv2d(3, 32, kernel_size = 3, stride = 1, padding = 3,bias = False)#320
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace = True)
        self.maxpool = nn.MaxPool2d(kernel_size = 2, stride = 2)
        self.res1 = Residual(32,32)
        self.res2 = Residual(32,32)

        self.res3 = Residual(32,32)
        self.res4 = Residual(32,32)

        self.res5 = Residual(32,32)
        self.res6 = Residual(32,32)

        #self.lr1 = nn.Linear(64*16*16,256)
        self.gap = nn.AvgPool2d(kernel_size = 14, stride = 1)
        self.lr1 = nn.Linear(32,nOut)
        #self.lr2 = nn.Linear(256,nOut)
    def forward(self,x):#Bx3X224x224
        x = self.conv1(x)#Bx64x224x224
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)#Bx64x112x112
        x = self.res1(x)
        x = self.res2(x)
        x = self.maxpool(x)#Bx64x56x56
        x = self.res3(x)
        x = self.res4(x)
        x = self.maxpool(x)#Bx64x28x28
        x = self.res5(x)
        x = self.res6(x)
        x = self.maxpool(x)#Bx64x14x14
        #x_reshaped = x.view(x.size(0),-1)
        #print x.shape
        #x = self.lr1(x_reshaped)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.lr1(x)
        #x = self.lr2(x)

        return x


# In[5]:


class FSNet_CAM(nn.Module):
    def __init__(self,nOut):
        super(FSNet_CAM, self).__init__()
        self.nOut = nOut
        self.conv1 = nn.Conv2d(3, 32, kernel_size = 3, stride = 1, padding = 3,bias = False)#320
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace = True)
        self.maxpool = nn.MaxPool2d(kernel_size = 2, stride = 2)
        self.res1 = Residual(32,32)
        self.res2 = Residual(32,32)

        self.res3 = Residual(32,32)
        self.res4 = Residual(32,32)

        self.res5 = Residual(32,32)
        self.res6 = Residual(32,32)

        #self.lr1 = nn.Linear(64*16*16,256)
        #self.gap = nn.AvgPool2d(kernel_size = 14, stride = 1)
        #self.lr1 = nn.Linear(32,nOut)
        #self.lr2 = nn.Linear(256,nOut)
    def forward(self,x):#Bx3X224x224
        x = self.conv1(x)#Bx64x224x224
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)#Bx64x112x112
        x = self.res1(x)
        x = self.res2(x)
        x = self.maxpool(x)#Bx64x56x56
        x = self.res3(x)
        x = self.res4(x)
        x = self.maxpool(x)#Bx64x28x28
        x = self.res5(x)
        x = self.res6(x)
        #x = self.maxpool(x)#Bx64x14x14
        #x_reshaped = x.view(x.size(0),-1)
        #print x.shape
        #x = self.lr1(x_reshaped)
        #x = self.gap(x)
        #x = x.view(x.size(0), -1)
        #x = self.lr1(x)
        #x = self.lr2(x)

        return x


# In[16]:


def GetPredict(img):
    model.eval()
    test_img = np.asarray(Image.open(os.path.join(IMGDIR, 'val', img)).convert('RGB'))
    test_img = test_img.astype(np.float32)
    test_img = test_img/255.0
    test_img = test_img.transpose((2,0,1))
    test_tensor = torch.from_numpy(test_img)
    output = model(torch.autograd.Variable(torch.unsqueeze(test_tensor, 0).to(device)))
    #print output
    _, preds = torch.max(output, 1)
    return preds.cpu().data.numpy()[0]


# In[7]:


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
trainingloss = AverageMeter()
testingloss = AverageMeter()
writer = SummaryWriter()


# In[8]:


input_test = val_dataset.files
target_test = val_dataset.labels
best_acc = 0
def train(epoch, model, criterion, optimizer):
    global best_acc
    train_acc = step('train', epoch, train_loader, model, criterion, optimizer)

    result_list = []
    for test_img in input_test:
        result_list.append(GetPredict(test_img))
    cm = confusion_matrix(target_test, result_list)
    nCorrects = 0
    nclasses = len(val_dataset.classes)
    for i in range(nclasses):
        nCorrects += cm[i][i]
    val_total = len(val_dataset)
    print('val acc:', nCorrects/val_total)
    tensor_val_acc = torch.tensor(nCorrects/val_total)
    writer.add_scalar('val acc', tensor_val_acc, epoch)
    if nCorrects/val_total > best_acc:
        best_acc = nCorrects/val_total
        print('best at:', epoch)
        torch.save(model, os.path.join(MODELDIR, 'ResNet_best.pth'))


# In[9]:


LossFunction = nn.CrossEntropyLoss()

def step(split, epoch, dataLoader, model, criterion, optimizer = None):
    if split == 'train':
        model.train()
    else:
        model.eval()
    running_corrects = 0
    for i, (input, target) in enumerate(dataLoader):
        if split == 'train':
            target = target.to(device)
            #print input.shape
            output = model(input.float().to(device))
            _, preds = torch.max(output, 1)
            loss = LossFunction(output, target)#input target

            running_corrects += torch.sum(preds == target.data)
            epoch_acc = running_corrects.double() / len(train_dataset)

            trainingloss.update(loss.data, input.size(0))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        else:
            with torch.no_grad():

                #input_var = torch.autograd.Variable(input).float().cuda()
                #target_var = torch.autograd.Variable(target).float().cuda()
                #input_var = torch.autograd.Variable(input).float()
                target = target.to(device)
                output = model(input.float().to(device))
                _, preds = torch.max(output, 1)
                loss = LossFunction(output, target)#input target

                running_corrects += torch.sum(preds == target.data)
                epoch_acc = running_corrects.double() / len(val_dataset)
                testingloss.update(loss.data, input.size(0))
    if split == 'train':
        print('{} loss:'.format(split), trainingloss.avg)
        print('{} acc:'.format(split), epoch_acc)
        writer.add_scalar('data/loss', trainingloss.avg, epoch)
        writer.add_scalar('data/acc', epoch_acc, epoch)
        return epoch_acc.cpu().data.numpy()
    else:
        #print('{} loss:'.format(split), testingloss.avg)
        print('{} acc:'.format(split), epoch_acc)
        return epoch_acc.cpu().data.numpy()


# In[10]:


nfeats = 5
model = FSNet(nfeats)
model = model.to(device)

# Observe that all parameters are being optimized
optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)


# In[11]:


nEpoch = 200
best_acc = 0
best_lj = 1
best_gj = 1
#writer = SummaryWriter()
for epoch in range(1,nEpoch+1):
    print('Epoch:', epoch)
    train(epoch, model, LossFunction, optimizer)#[N, C, W, H] format
    if epoch % 10 == 0:
        torch.save(model, os.path.join(MODELDIR, 'ResNet_{}.pth'.format(epoch)))


# In[17]:


model = torch.load(os.path.join(MODELDIR, 'ResNet_best.pth'), map_location=device)
#model = model.cpu()
pretrained_dict = model.state_dict()
model_cam = FSNet_CAM(7).to(device)
model_cam_dict = model_cam.state_dict()
new_dict = {k: v for k, v in list(pretrained_dict.items()) if k in model_cam.state_dict()}
model_cam_dict.update(new_dict)
# 3. load the new state dict
model_cam.load_state_dict(model_cam_dict)


# In[12]:


input_test = val_dataset.files
target_test = val_dataset.labels
NUM = min(309, len(val_dataset) - 1) #140
img = input_test[NUM]
print(target_test[NUM])
print(img)


# In[95]:


#get CAM
model_cam.eval()
test_img = np.asarray(Image.open(os.path.join(IMGDIR, 'val', img)).convert('RGB'))
plt.figure()
plt.axis('off')
plt.imshow(test_img)
test_img = test_img.astype(np.float32)
test_img = test_img/255.0
test_img = test_img.transpose((2,0,1))
test_tensor = torch.from_numpy(test_img)
output = model_cam(torch.autograd.Variable(torch.unsqueeze(test_tensor, 0).to(device)))
features = output[0].cpu().detach().numpy()
w = model.state_dict()['lr1.weight'].cpu().numpy()
w.shape
cam = np.zeros((28,28)).astype(float)
for i in range(32):
    cam += max(0,w[0][i])*features[i]
    #cam += w[0][i]*features[i]


# In[96]:


from scipy.ndimage import zoom as scipy_zoom
unsample_cam = scipy_zoom(cam, 224.0/28.0, order=1)

unsample_cam -= np.min(unsample_cam)
unsample_cam = unsample_cam.astype(float)
unsample_cam /= np.max(unsample_cam)
plt.axis('off')
plt.imshow(unsample_cam*255, cmap = 'gray')


# In[18]:


import time
start = time.perf_counter()
result_list = []
for test_img in input_test:
    result_list.append(GetPredict(test_img))
elapsed = (time.perf_counter() - start)
print("Time used:", elapsed)


# In[15]:


cm = confusion_matrix(target_test, result_list)
print(cm)
nclasses = len(val_dataset.classes)
normalized_cm = np.zeros((nclasses, nclasses))
for i in range(nclasses):
    for j in range(nclasses):
        normalized_cm[i][j] = float(cm[i][j])/sum(cm[i])
print(normalized_cm)
