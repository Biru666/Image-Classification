
# coding: utf-8

# In[1]:


import numpy as np
import torch
import torchvision
from torchvision import datasets, transforms


# In[2]:


# load and preprocess images
data_dir = "testdata/"

transform = transforms.Compose([transforms.Resize((200, 200)),
                                transforms.RandomRotation(degrees=[-90, 90]),
                                transforms.RandomHorizontalFlip(p=0.5),
                                transforms.RandomVerticalFlip(p=0.5),
                                transforms.ToTensor()])

dataset = datasets.ImageFolder(data_dir, transform=transform)

testloader = torch.utils.data.DataLoader(dataset, batch_size=72, shuffle=True)


# In[3]:


import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 12, 3, 1, 1)
        self.conv2 = nn.Conv2d(12, 32, 3, 1, 1)
        self.conv3 = nn.Conv2d(32, 64, 3, 1, 1)
        self.conv4 = nn.Conv2d(64, 128, 3, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout2d(0.25)
        self.fc1 = nn.LazyLinear(32)
        self.fc2 = nn.Linear(32, 12)
        self.fc3 = nn.Linear(12, 3)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.pool(F.relu(self.conv4(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


net = Net()
net = torch.load('./model.pth')


# In[4]:


classes = ['cherry', 'strawberry', 'tomato']
correct_pred = {classname: 0 for classname in classes}
total_pred = {classname: 0 for classname in classes}
# since we're not training, we don't need to calculate the gradients for our outputs
with torch.no_grad():
    for data in testloader:
        images, labels = data
        # calculate outputs by running images through the network
        outputs = net(images)
        # the class with the highest energy is what we choose as prediction
        _, predicted = torch.max(outputs.data, 1)
        for label, predicted in zip(labels, predicted):
            if label == predicted:
                correct_pred[classes[label]] += 1
            total_pred[classes[label]] += 1
        

total = 0        
for classname, correct_count in correct_pred.items():
    accuracy = 100 * float(correct_count) / total_pred[classname]
    total += accuracy
    print("Accuracy for class {:5s} is: {:.1f} %".format(classname,
                                                   accuracy))

print('Accuracy of the network on the 10000 test images: %.4f %%' % (total/len(classes)))    

