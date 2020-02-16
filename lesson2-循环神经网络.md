## 循环神经网络
RNN(recurrent neural network)包含输入层、隐藏层、输出层。RNN在层之间的神经元之间也建立的权连接。随着序列的不断推进，前面的隐层将会影响后面的隐层。  

## GRU
GRU通过门控制前面的有效信息和当前信息的状态。GRU由重置门和更新门。   
相较于RNN，GRU捕捉时间序列中时间步较大的依赖关系。其中，重置门有助于捕捉时间序列里短期的依赖关系，更新门有助于捕捉时间序列长期的依赖关系。

GRU模型两种实现方式：
1. 手动编写    
```
def gru(inputs, state, params):
    W_xz, W_hz, b_z, W_xr, W_hr, b_r, W_xh, W_hh, b_h, W_hq, b_q = params
    H, = state
    outputs = []
    for X in inputs:
        Z = torch.sigmoid(torch.matmul(X, W_xz) + torch.matmul(H, W_hz) + b_z)
        R = torch.sigmoid(torch.matmul(X, W_xr) + torch.matmul(H, W_hr) + b_r)
        H_tilda = torch.tanh(torch.matmul(X, W_xh) + R * torch.matmul(H, W_hh) + b_h)
        H = Z * H + (1 - Z) * H_tilda
        Y = torch.matmul(H, W_hq) + b_q
        outputs.append(Y)
    return outputs, (H,)
```
2. 简洁实现    
`
gru_layer = nn.GRU(input_size=vocab_size, hidden_size=num_hiddens)
`

# LSTM(Long short-term memory)
LSTM由遗忘门(forget gate)、输入门(input gate)、输出门(output gate)、记忆细胞(memory gate)四部分组成。     
(1) 遗忘门:控制上一时间步的记忆细胞     
(2) 输入门:控制当前时间步的输入      
(3) 输出门:控制从记忆细胞到隐藏状态     
(4) 记忆细胞：一种特殊的隐藏状态的信息的流动     
记忆细胞是一种特殊的隐藏状态的信息流动。是一层特殊的隐藏层，用于记录额外的信息。与H 隐藏层个数相同。
相比较GRU，多了记忆细胞。     
遗忘门、输入门、输出门都是由隐藏状态和输入两部分组成，经过Sigmoid函数，将值转换到[0,1]，0代表门全关，1代表门全开。    
代码实现方式：    
1. 手动编写          
参数初始化，共12个参数。
```        
W_xi, W_hi, b_i = _three()  # 输入门参数     
W_xf, W_hf, b_f = _three()  # 遗忘门参数     
W_xo, W_ho, b_o = _three()  # 输出门参数     
W_xc, W_hc, b_c = _three()  # 候选记忆细胞参数
```
LSTM模型
```
def lstm(inputs, state, params):           
    [W_xi, W_hi, b_i, W_xf, W_hf, b_f, W_xo, W_ho, b_o, W_xc, W_hc, b_c, W_hq, b_q] = params
    (H, C) = state
    outputs = []
    for X in inputs:
        I = torch.sigmoid(torch.matmul(X, W_xi) + torch.matmul(H, W_hi) + b_i)
        F = torch.sigmoid(torch.matmul(X, W_xf) + torch.matmul(H, W_hf) + b_f)
        O = torch.sigmoid(torch.matmul(X, W_xo) + torch.matmul(H, W_ho) + b_o)
        C_tilda = torch.tanh(torch.matmul(X, W_xc) + torch.matmul(H, W_hc) + b_c)
        C = F * C + I * C_tilda
        H = O * C.tanh()
        Y = torch.matmul(H, W_hq) + b_q
        outputs.append(Y)
    return outputs, (H, C)
```
2. 简洁实现
```   
lstm_layer = nn.LSTM(input_size=vocab_size, hidden_size=num_hiddens)
```
## 深度循环神经网络
相比较循环神经网络，深度神经网络可以提取到更高层、更抽象的信息，达到更好的效果。
实现深层循环神经网络需要修改 nn.LSTM 函数中的参数：num_layers。代码如下：     
`
gru_layer = nn.LSTM(input_size=vocab_size, hidden_size=num_hiddens,num_layers=2)       
`       
经过试验验证，num_layers = 2 的结果要比num_layers = 6的效果要好。   
说明深度循环神经网络并非越深越好。原因有二：(1) 对数据集要求更高。 (2) 提取到的内容更抽象，更复杂。

## 双向神经循环网络
在NLP中较常用。前向的隐藏层和后向的隐藏层用concat方式进行连接。可以考虑到当前步数前后时间步对它的影响。
简洁实现代码如下：       
`
gru_layer = nn.GRU(input_size=vocab_size, hidden_size=num_hiddens,bidirectional=True)
`
