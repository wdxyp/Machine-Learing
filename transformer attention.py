
# 1. 数据集生成
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 设置随机种子以确保结果可重复
np.random.seed(42)

# 生成时间序列数据
time = np.arange(0,1000,1)
normal_data = np.sin(0.02 * time) + np.random.normal(0, 0.1, len(time))
anomaly_data = normal_data.copy()

# 在随机位置插入异常值
anomaly_indices = np.random.choice(len(time), size=20, replace=False)
anomaly_data[anomaly_indices] += np.random.normal(5, 1, len(anomaly_indices))

# 数据存储为 DataFrame
df = pd.DataFrame({
    'time': time,
    'value': anomaly_data,
    'normal_value': normal_data
})

# 绘制生成的时间序列数据
plt.figure(figsize=(10, 6))
plt.plot(df['time'], df['normal_value'], label='Normal Data')
plt.plot(df['time'], df['value'], label='Data with Anomalies', color='red')
plt.scatter(df['time'][anomaly_indices], df['value'][anomaly_indices], color='blue', label='Anomalies', s=50)
plt.title('Generated Time Series with Anomalies')
plt.legend()
plt.show()

# 2. 构建LSTM-Attention模型
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# 定义LSTM模型，加入Attention机制
class LSTMAttentionModel(nn.Module):
    def __init__(self, input_size, hidden_size, attention_size, num_layers):
        super(LSTMAttentionModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.attention = nn.Linear(hidden_size, attention_size)
        self.attention_combine = nn.Linear(attention_size, 1)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # LSTM输出
        lstm_out, _ = self.lstm(x)

        # 计算Attention权重
        attention_weights = torch.tanh(self.attention(lstm_out))
        attention_weights = torch.softmax(self.attention_combine(attention_weights), dim=1)

        # 通过Attention加权LSTM输出
        attended_output = torch.sum(lstm_out * attention_weights, dim=1)

        # 通过全连接层预测
        output = self.fc(attended_output)
        return output

# 定义虚拟数据集
class TimeSeriesDataset(Dataset):
    def __init__(self, data, window_size):
        self.data = data
        self.window_size = window_size
    def __len__(self):
        return len(self.data) - self.window_size
    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.data[idx:idx + self.window_size]),
            torch.FloatTensor([self.data[idx + self.window_size]])
        )

# 超参数设置
input_size = 1
hidden_size = 64
attention_size = 32
num_layers = 1
window_size = 30
batch_size = 32
epochs = 50

# 处理数据
data = df['value'].values
dataset = TimeSeriesDataset(data, window_size)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# 模型初始化
model = LSTMAttentionModel(input_size, hidden_size, attention_size, num_layers)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

#3. 模型训练
# 模型训练过程
for epoch in range(epochs):
    running_loss = 0.0
    for inputs, labels in dataloader:
        inputs = inputs.unsqueeze(-1)
    
        # 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # 反向传播与优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
        running_loss += loss.item()

    print(f'Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(dataloader)}')

# 用训练好的模型检测异常
model.eval()
predicted = []
for i in range(len(df) - window_size):
    input_data = torch.FloatTensor(df['value'][i:i + window_size].values).unsqueeze(0).unsqueeze(-1) # type: ignore[attr-defined]
    with torch.no_grad():
        predicted.append(model(input_data).item())

# 结果可视化
df['predicted'] = np.nan
df.loc[window_size:, 'predicted'] = predicted

plt.figure(figsize=(10, 6))
plt.plot(df['time'], df['value'], label='Actual Data')
plt.plot(df['time'], df['predicted'], label='Predicted Data', color='green')
plt.title('Anomaly Detection Using LSTM-Attention Model')
plt.legend()
plt.show()

# 4. 数据分析图形展示
#2. 误差图（Error Plot）
df['error'] = np.abs(df['value'] - df['predicted'])
plt.figure(figsize=(10, 6))
plt.plot(df['time'], df['error'], label='Prediction Error', color='purple')
plt.title('Prediction Error Over Time')
plt.legend()
plt.show()
#3. 误差分布图
sns.histplot(df['error'].dropna(), kde=True, color='orange') # type: ignore[attr-defined]
plt.title('Error Distribution')
plt.show()

# 4. 注意力权重可视化
# 提取Attention权重并绘制热力图
def extract_attention_weights(model, data):
    with torch.no_grad():
        lstm_out, _ = model.lstm(data.unsqueeze(0).unsqueeze(-1))
        attention_weights = model.attention(lstm_out)
        attention_weights = torch.softmax(model.attention_combine(torch.tanh(attention_weights)), dim=1)
        return attention_weights.squeeze().numpy()

# 在某个样本上可视化Attention权重
sample_data = torch.FloatTensor(df['value'][:window_size].values)# type: ignore[attr-defined]
attention_weights = extract_attention_weights(model, sample_data)

plt.figure(figsize=(10, 2))
sns.heatmap(attention_weights.reshape(1, -1), cmap='coolwarm', annot=True)
plt.title('Attention Weights for a Sample Sequence')
plt.show()
"""
5. 模型优化与调参在调参过程中，我们可以从以下几个方面进行优化：
1. 网络架构优化：增加LSTM层数或隐藏层维度，使模型能够更好地捕捉复杂的时间依赖。
使用双向LSTM（Bi-LSTM），增强对过去和未来信息的捕捉。
2. 超参数调整：调整学习率、批量大小和Attention层的大小以控制模型的训练过程。
增加dropout层，以防止过拟合。
3. 数据预处理：可以通过时间序列平滑、差分处理来减少数据中的噪声，增强模型性能。
使用更复杂的异常生成方式，模拟更符合实际场景的异常点。
4. Loss函数优化：可以使用加权MSELoss，使模型更加注重异常点的检测。
引入基于概率的损失函数，比如Negative Log-Likelihood Loss，用于增强模型的异常检测能力。
5. 模型集成：可以通过集成学习（例如不同模型的堆叠或加权平均），提高模型的鲁棒性和预测性能。
大家可以手动操作一下，希望对后面大家的实验有帮助~
"""
