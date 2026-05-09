import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import re
import random
import os
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import roc_auc_score
DEVICE = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')


def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)  # 为了禁止hash随机化，使得实验可复现
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

class GetLoader1(torch.utils.data.Dataset):
    def __init__(self, factor='STAS'):
        data_keys=os.listdir("./ctdata_stage/npydata_roi_simplify/validation1/")
        #x_train, x_valid = train_test_split(data_keys, test_size=0.2, random_state=1)
        self.factor = factor
        self.dataset = data_keys
        self.n_data = len(data_keys)

    def __getitem__(self, item):
        factor_items = ['VPI', 'STAS', 'LVI']
        x_data = np.load("./ctdata_stage/npydata_roi_simplify/validation1/" + self.dataset[item])
        y_data = re.split("_", self.dataset[item][:-4])[factor_items.index(self.factor) + 1]
        x_data = torch.from_numpy(x_data)
        y_data = torch.from_numpy(np.array([int(y_data)]))
        return x_data, y_data

    def __len__(self):
        return self.n_data

class GetLoader2(torch.utils.data.Dataset):
    def __init__(self, factor='STAS'):
        data_keys = os.listdir("./ctdata_stage/npydata_roi_simplify/validation2/")
        #x_train, x_valid = train_test_split(data_keys, test_size=0.2, random_state=1)
        self.factor = factor
        self.dataset = data_keys
        self.n_data = len(data_keys)

    def __getitem__(self, item):
        factor_items = ['VPI', 'STAS', 'LVI']
        x_data = np.load("./ctdata_stage/npydata_roi_simplify/validation2/" + self.dataset[item])
        y_data = re.split("_", self.dataset[item][:-4])[factor_items.index(self.factor) + 1]
        x_data = torch.from_numpy(x_data)
        y_data = torch.from_numpy(np.array([int(y_data)]))
        return x_data, y_data

    def __len__(self):
        return self.n_data

def sesp_results(y_true, y_pred):
    TP = ((y_pred == 1) & (y_true == 1)).sum()
    # TN    predict 和 label 同时为0
    TN = ((y_pred == 0) & (y_true == 0)).sum()
    # FN    predict 0 label 1
    FN = ((y_pred == 0) & (y_true == 1)).sum()
    # FP    predict 1 label 0
    FP = ((y_pred == 1) & (y_true == 0)).sum()
    Se = TP / (TP + FN)
    Sp = TN / (TN + FP)

    return Se, Sp

def save_model(net, filename):
    """Save trained model."""
    torch.save(net.state_dict(), filename)
    print("finished save pretrained model to: {}".format(filename))


def init_weight(net, restore):
    net.load_state_dict(torch.load(restore))
    print("Restore model from: {}".format(restore))
    return net

def load_test_data(factor="STAS"):
    dataset1 = GetLoader1(factor=factor)
    dataloader1 = torch.utils.data.DataLoader(dataset=dataset1, batch_size=64, shuffle=False)
    return dataloader1

def load_test_data1(factor="STAS"):
    dataset1 = GetLoader2(factor=factor)
    dataloader1 = torch.utils.data.DataLoader(dataset=dataset1, batch_size=64, shuffle=False)
    return dataloader1

class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=False):
        super(SeparableConv2d, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, dilation, groups=in_channels,
                               bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, 1, 1, bias=bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pointwise(x)
        return x


class Block(nn.Module):
    def __init__(self, in_filters, out_filters, reps, strides=1, start_with_relu=True, grow_first=True, dilation=1):
        super(Block, self).__init__()

        # skip connections
        if out_filters != in_filters or strides != 1:
            self.skip = nn.Conv2d(in_filters, out_filters, 1, stride=strides, bias=False)
            self.skipbn = nn.BatchNorm2d(out_filters)
        else:
            self.skip = None

        rep = []

        filters = in_filters
        if grow_first:
            rep.append(nn.ReLU(inplace=True))
            rep.append(
                SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=dilation, dilation=dilation, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))
            filters = out_filters

        for i in range(reps - 1):
            rep.append(nn.ReLU(inplace=True))
            rep.append(SeparableConv2d(filters, filters, 3, stride=1, padding=dilation, dilation=dilation, bias=False))
            rep.append(nn.BatchNorm2d(filters))

        if not grow_first:
            rep.append(nn.ReLU(inplace=True))
            rep.append(
                SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=dilation, dilation=dilation, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))

        if not start_with_relu:
            rep = rep[1:]
        else:
            rep[0] = nn.ReLU(inplace=False)

        if strides != 1:
            rep.append(nn.MaxPool2d(3, strides, 1))
        self.rep = nn.Sequential(*rep)

    def forward(self, inp):
        x = self.rep(inp)

        if self.skip is not None:
            skip = self.skip(inp)
            skip = self.skipbn(skip)
        else:  # middle flow
            skip = inp
        x += skip
        return x


class Xception(nn.Module):

    def __init__(self, num_classes=1000, replace_stride_with_dilation=None):
        super(Xception, self).__init__()

        self.num_classes = num_classes
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False, False]
        if len(replace_stride_with_dilation) != 4:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 4-element tuple, got {}".format(replace_stride_with_dilation))

        self.conv1 = nn.Conv2d(1, 32, 3, 2, 0, bias=False)  # 1 / 2
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(32, 64, 3, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU(inplace=True)
        # do relu here

        self.block1 = self._make_block(64, 128, 2, 2, start_with_relu=False, grow_first=True,
                                       dilate=replace_stride_with_dilation[0])  # 1 / 4
        self.block2 = self._make_block(128, 256, 2, 2, start_with_relu=True, grow_first=True,
                                       dilate=replace_stride_with_dilation[1])  # 1 / 8
        self.block3 = self._make_block(256, 728, 2, 2, start_with_relu=True, grow_first=True,
                                       dilate=replace_stride_with_dilation[2])  # 1 / 16

        self.block4 = self._make_block(728, 728, 3, 1, start_with_relu=True, grow_first=True,
                                       dilate=replace_stride_with_dilation[2])
        self.block5 = self._make_block(728, 728, 3, 1, start_with_relu=True, grow_first=True,
                                       dilate=replace_stride_with_dilation[2])
        self.block6 = self._make_block(728, 728, 3, 1, start_with_relu=True, grow_first=True,
                                       dilate=replace_stride_with_dilation[2])
        self.block7 = self._make_block(728, 728, 3, 1, start_with_relu=True, grow_first=True,
                                       dilate=replace_stride_with_dilation[2])

        self.block8 = self._make_block(728, 728, 3, 1, start_with_relu=True, grow_first=True,
                                       dilate=replace_stride_with_dilation[2])
        self.block9 = self._make_block(728, 728, 3, 1, start_with_relu=True, grow_first=True,
                                       dilate=replace_stride_with_dilation[2])
        self.block10 = self._make_block(728, 728, 3, 1, start_with_relu=True, grow_first=True,
                                        dilate=replace_stride_with_dilation[2])
        self.block11 = self._make_block(728, 728, 3, 1, start_with_relu=True, grow_first=True,
                                        dilate=replace_stride_with_dilation[2])

        self.block12 = self._make_block(728, 1024, 2, 2, start_with_relu=True, grow_first=False,
                                        dilate=replace_stride_with_dilation[3])  # 1 / 32

        self.conv3 = SeparableConv2d(1024, 1536, 3, 1, 1, dilation=self.dilation)
        self.bn3 = nn.BatchNorm2d(1536)
        self.relu3 = nn.ReLU(inplace=True)

        # do relu here
        self.conv4 = SeparableConv2d(1536, 2048, 3, 1, 1, dilation=self.dilation)
        self.bn4 = nn.BatchNorm2d(2048)

        self.fc = nn.Linear(2048, num_classes)

    def _make_block(self, in_filters, out_filters, reps, strides=1, start_with_relu=True, grow_first=True,
                    dilate=False):
        if dilate:
            self.dilation *= strides
            strides = 1
        return Block(in_filters, out_filters, reps, strides, start_with_relu=start_with_relu, grow_first=grow_first,
                     dilation=self.dilation)

    def features(self, input):
        x = self.conv1(input)
        x = self.bn1(x)
        x = self.relu1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.block10(x)
        x = self.block11(x)
        x = self.block12(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)

        x = self.conv4(x)
        x = self.bn4(x)
        return x

    def logits(self, features):
        x = nn.ReLU(inplace=True)(features)

        x = F.adaptive_avg_pool2d(x, (1,1))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def forward(self, input):
        x = self.features(input)
        x = self.logits(x)
        return x


def softmax(data):
    softmax_output=np.zeros((data.shape[0],data.shape[1]))
    for i in range(len(data)):
        z=data[i]
        exp_z = np.exp(z)

        # 计算softmax
        softmax_output[i] = exp_z / np.sum(exp_z)

    return softmax_output

def test(model,factor):
    dataloader1 = load_test_data(factor=factor)
    model.eval()
    true_value = np.zeros((1,))
    pred_value = np.zeros((1, 2))
    with torch.no_grad():
        for _, (t_img, t_label) in enumerate(dataloader1):
            t_img, t_label = t_img.type(torch.FloatTensor), t_label.type(torch.FloatTensor)
            t_img, t_label = t_img.to(DEVICE), t_label.to(DEVICE)
            #t_label = t_label.squeeze(1)
            t_img, t_label = t_img.unsqueeze(1), t_label.squeeze(1)
            class_output = model(t_img)

            class_output_np = class_output.to(torch.device('cpu')).numpy()
            label_np = t_label.to(torch.device('cpu')).numpy()
            true_value = np.concatenate((true_value, label_np))
            pred_value = np.concatenate((pred_value, class_output_np))

    true_value = true_value[1:]
    pred_value = pred_value[1:]
    pred_value1 = np.argmax(pred_value,axis=1)
    F1_macro = f1_score(true_value, pred_value1, average='macro')
    F1s = f1_score(true_value, pred_value1, average=None)
    acc1 = accuracy_score(true_value, pred_value1)
    F1_macro1 = np.mean(np.array(F1s)[1:])
    print('Acc: {:.6f},F1_macro: {:.6f}'.format(acc1, F1_macro))
    print(F1s)
    print(F1_macro1)
    y_scores = np.zeros((len(true_value, )))
    pred_value = softmax(pred_value)
    for iii in range(len(y_scores)):
        #y_scores[iii] = pred_value[iii][pred_value1[iii]]
        y_scores[iii] = pred_value[iii][1]
    # 计算AUC
    auc_value = roc_auc_score(true_value, y_scores)
    print('AUC:', auc_value)
    np.save("./results/validation1_"+factor+"_true.npy", true_value)
    np.save("./results/validation1_"+factor+"_pre.npy", pred_value1)
    np.save("./results/validation1_"+factor+"_prescore.npy",y_scores)

    dataloader1 = load_test_data1(factor=factor)
    model.eval()
    true_value = np.zeros((1,))
    pred_value = np.zeros((1, 2))
    with torch.no_grad():
        for _, (t_img, t_label) in enumerate(dataloader1):
            t_img, t_label = t_img.type(torch.FloatTensor), t_label.type(torch.FloatTensor)
            t_img, t_label = t_img.to(DEVICE), t_label.to(DEVICE)
            #t_label = t_label.squeeze(1)
            t_img, t_label = t_img.unsqueeze(1), t_label.squeeze(1)
            class_output = model(t_img)

            class_output_np = class_output.to(torch.device('cpu')).numpy()
            label_np = t_label.to(torch.device('cpu')).numpy()
            true_value = np.concatenate((true_value, label_np))
            pred_value = np.concatenate((pred_value, class_output_np))

    true_value = true_value[1:]
    pred_value = pred_value[1:]
    pred_value1 = np.argmax(pred_value, axis=1)
    F1_macro = f1_score(true_value, pred_value1, average='macro')
    F1s = f1_score(true_value, pred_value1, average=None)
    acc1 = accuracy_score(true_value, pred_value1)
    F1_macro1 = np.mean(np.array(F1s)[1:])
    print('Acc: {:.6f},F1_macro: {:.6f}'.format(acc1, F1_macro))
    print(F1s)
    print(F1_macro1)
    y_scores = np.zeros((len(true_value, )))
    pred_value = softmax(pred_value)
    for iii in range(len(y_scores)):
        #y_scores[iii] = pred_value[iii][pred_value1[iii]]
        y_scores[iii] = pred_value[iii][1]
    # 计算AUC
    auc_value = roc_auc_score(true_value, y_scores)
    print('AUC:', auc_value)
    np.save("./results_validation2_"+factor+"_true.npy", true_value)
    np.save("./results/validation2_"+factor+"_pre.npy", pred_value1)
    np.save("./results/validation2_"+factor+"_prescore.npy", y_scores)

def get_best_model_name(filename):
    pathDirs = os.listdir(filename)
    index_list = []
    best_filename = ''
    for pathDir in pathDirs:
        index_list.append(int(re.split('_', pathDir)[2]))
    if len(index_list) > 0:
        a = index_list.index(max(index_list))
        best_filename = filename + pathDirs[a]
    else:
        print(filename + ' no pth!')
    return best_filename

if __name__ == '__main__':
    factor='VPI'#'VPI','STAS','LVI'
    model = Xception(num_classes=2, replace_stride_with_dilation=None).to(DEVICE)
    model = model.to(DEVICE)
    save_filename = get_best_model_name('./model/xce2d_'+factor+'/')
    model = init_weight(model, save_filename)
    print('test set:')
    test(model,factor) #test set
    del model
    
