# Transformer Block 完全解析：生动比喻 + 专业知识 + 数学原理

> 从零开始理解 Transformer 架构的核心组件，结合直观比喻和严谨的数学推导

---

## 目录

1. [概述](#概述)
2. [整体架构](#整体架构)
3. [Part 1: Multi-Head Self-Attention（多头自注意力机制）](#part-1-multi-head-self-attention)
4. [Part 2: Feed-Forward Network（前馈神经网络）](#part-2-feed-forward-network)
5. [关键技术细节](#关键技术细节)
6. [完整数学推导](#完整数学推导)
7. [参数量与计算复杂度分析](#参数量与计算复杂度分析)
8. [为什么这样设计？](#为什么这样设计)

---

## 概述

### 什么是 Transformer Block？

**Transformer Block** 是 Transformer 架构的基本构建单元。GPT-2 (small) 将这个 Block **堆叠 12 层**，形成深度神经网络。

### 核心组件

```python
class Block(nn.Module):
    def __init__(self, config):
        self.ln_1 = LayerNorm(768)              # 层归一化 1
        self.attn = CausalSelfAttention(...)    # 多头自注意力
        self.ln_2 = LayerNorm(768)              # 层归一化 2
        self.mlp = MLP(...)                     # 前馈神经网络

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))   # 残差连接 1
        x = x + self.mlp(self.ln_2(x))    # 残差连接 2
        return x
```

### GPT-2 (small) 配置

| 参数 | 值 | 说明 |
|------|-----|------|
| `n_layer` | 12 | Transformer Block 数量 |
| `n_head` | 12 | 注意力头数量 |
| `n_embd` | 768 | 嵌入维度 |
| `vocab_size` | 50,257 | 词汇表大小 |
| `block_size` | 1024 | 最大序列长度 |
| `总参数量` | 124M | 约 1.24 亿参数 |

---

## 整体架构

### 🎓 生动比喻：学习小组讨论

想象一个**学习小组**正在进行头脑风暴，每个成员代表一个 **token**（词）：

**句子示例**：`"The cat sat"`
- 👤 成员 1 = "The"
- 🐱 成员 2 = "cat"
- 💺 成员 3 = "sat"

每个成员脑中有 **768 个想法**（向量维度），通过两个阶段深化理解：

1. **小组讨论（Self-Attention）**：成员之间互相交流信息
2. **个人思考（MLP）**：每个成员独立消化吸收

### 📊 数据流程图

```
输入 x: shape (seq_len, 768)
    ↓
┌─────────────────────────────────────────────────────┐
│  Layer Normalization 1                              │
│  标准化输入，稳定训练                                │
└─────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────┐
│  Multi-Head Self-Attention                          │
│  ├─ Linear(768 → 2304) 生成 Q, K, V                │
│  ├─ 拆分为 12 个头，每头 64 维                      │
│  ├─ 注意力计算：Attention(Q,K,V)                    │
│  ├─ 拼接 12 个头的输出                              │
│  └─ Linear(768 → 768) 输出投影                     │
└─────────────────────────────────────────────────────┘
    ↓
  ┌─ Residual Connection 1: x_new = x + attn(x)
    ↓
┌─────────────────────────────────────────────────────┐
│  Layer Normalization 2                              │
└─────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────┐
│  Feed-Forward Network (MLP)                         │
│  ├─ Linear(768 → 3072)                              │
│  ├─ GELU 激活函数                                   │
│  └─ Linear(3072 → 768)                              │
└─────────────────────────────────────────────────────┘
    ↓
  ┌─ Residual Connection 2: x_final = x_new + mlp(x_new)
    ↓
输出: shape (seq_len, 768)
```

---

## Part 1: Multi-Head Self-Attention

### 🎯 核心思想

**Self-Attention** 让序列中的每个 token 能够：
1. **关注**其他 token（包括自己）
2. **提取**相关信息
3. **融合**上下文语义

### Step 1: Layer Normalization

#### 🎓 比喻
在讨论前，每个人先**整理思路**，确保大家在同一个"频道"上。

#### 📐 数学原理

对于输入向量 $\mathbf{x} \in \mathbb{R}^{d}$（其中 $d=768$）：

$$
\text{LayerNorm}(\mathbf{x}) = \gamma \odot \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

其中：
- $\mu = \frac{1}{d}\sum_{i=1}^{d} x_i$ （均值）
- $\sigma^2 = \frac{1}{d}\sum_{i=1}^{d} (x_i - \mu)^2$ （方差）
- $\gamma, \beta \in \mathbb{R}^{d}$ （可学习的缩放和偏移参数）
- $\epsilon = 10^{-5}$ （数值稳定性常数）
- $\odot$ 表示逐元素相乘

#### 💡 为什么需要？
- **稳定训练**：防止激活值过大或过小
- **加速收敛**：减少内部协变量偏移
- **适合 NLP**：对单个样本归一化，不依赖 batch 大小

#### 代码实现
```python
class LayerNorm(nn.Module):
    def __init__(self, ndim, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))   # γ
        self.bias = nn.Parameter(torch.zeros(ndim))    # β

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)
```

---

### Step 2: 生成 Query, Key, Value

#### 🎓 比喻
每个人准备三份材料：
- **Query（查询）**："我想了解什么？"
- **Key（钥匙）**："我能提供什么信息？"
- **Value（价值）**："我的核心知识是什么？"

#### 📐 数学原理

对于输入 $\mathbf{X} \in \mathbb{R}^{T \times d}$（$T$ 个 token，每个 $d=768$ 维）：

$$
\mathbf{Q} = \mathbf{X} \mathbf{W}_Q, \quad \mathbf{K} = \mathbf{X} \mathbf{W}_K, \quad \mathbf{V} = \mathbf{X} \mathbf{W}_V
$$

其中：
- $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V \in \mathbb{R}^{768 \times 768}$ 是可学习的权重矩阵
- $\mathbf{Q}, \mathbf{K}, \mathbf{V} \in \mathbb{R}^{T \times 768}$

**优化实现**：实际上一次性计算
$$
[\mathbf{Q} \mid \mathbf{K} \mid \mathbf{V}] = \mathbf{X} \mathbf{W}_{QKV}
$$
其中 $\mathbf{W}_{QKV} \in \mathbb{R}^{768 \times 2304}$（$2304 = 768 \times 3$）

#### 代码实现
```python
# 生成 Q, K, V
self.c_attn = nn.Linear(768, 768 * 3)  # 一次性投影
q, k, v = self.c_attn(x).split(768, dim=2)
```

---

### Step 3: 多头拆分（Multi-Head Split）

#### 🎓 比喻
分成 **12 个小讨论组**，每组从不同角度讨论：
- 小组 1：语法关系（主谓宾）
- 小组 2：语义相似性
- 小组 3：长距离依赖
- ...

#### 📐 数学原理

将 Q, K, V 拆分成 $h=12$ 个头：

$$
\mathbf{Q} \rightarrow [\mathbf{Q}^{(1)}, \mathbf{Q}^{(2)}, \ldots, \mathbf{Q}^{(12)}]
$$

每个头的维度：$d_k = d_v = \frac{768}{12} = 64$

**重塑操作**：
$$
\mathbf{Q}^{(i)} \in \mathbb{R}^{T \times 64}, \quad i = 1, 2, \ldots, 12
$$

#### 💡 为什么多头？
- **表示子空间**：每个头在不同的表示子空间中学习
- **捕捉多样模式**：语法、语义、位置等不同关系
- **并行计算**：12 个头同时计算，效率高

#### 代码实现
```python
B, T, C = x.size()  # Batch, Tokens, Channels(768)
n_head = 12
head_dim = C // n_head  # 64

# 重塑为多头形式：(B, T, n_head, head_dim)
q = q.view(B, T, n_head, head_dim).transpose(1, 2)  # (B, n_head, T, head_dim)
k = k.view(B, T, n_head, head_dim).transpose(1, 2)
v = v.view(B, T, n_head, head_dim).transpose(1, 2)
```

---

### Step 4: 计算注意力分数

#### 🎓 比喻
每个人用自己的 **Query** 问其他人的 **Key**："你和我有多相关？"

#### 📐 数学原理

对每个头 $i$，计算注意力分数矩阵：

$$
\mathbf{S}^{(i)} = \mathbf{Q}^{(i)} (\mathbf{K}^{(i)})^T \in \mathbb{R}^{T \times T}
$$

**矩阵元素含义**：
$$
S^{(i)}_{jk} = \sum_{d=1}^{64} Q^{(i)}_{j,d} \cdot K^{(i)}_{k,d}
$$
表示第 $j$ 个 token 的 Query 与第 $k$ 个 token 的 Key 的**点积相似度**。

#### 🔍 示例

对于句子 "The cat sat"（3 个 token）：

$$
\mathbf{S} = \begin{bmatrix}
Q_1 \cdot K_1 & Q_1 \cdot K_2 & Q_1 \cdot K_3 \\
Q_2 \cdot K_1 & Q_2 \cdot K_2 & Q_2 \cdot K_3 \\
Q_3 \cdot K_1 & Q_3 \cdot K_2 & Q_3 \cdot K_3
\end{bmatrix} = \begin{bmatrix}
58.3 & - & - \\
45.2 & 62.1 & - \\
12.4 & 38.7 & 55.9
\end{bmatrix}
$$

（上三角会被掩码处理）

#### 代码实现
```python
# 对每个头：(B, nh, T, 64) @ (B, nh, 64, T) -> (B, nh, T, T)
attn = q @ k.transpose(-2, -1)
```

---

### Step 5: 缩放（Scaled）

#### 📐 数学原理

$$
\mathbf{S}_{\text{scaled}} = \frac{\mathbf{S}}{\sqrt{d_k}} = \frac{\mathbf{Q} \mathbf{K}^T}{\sqrt{64}}
$$

#### 💡 为什么缩放？

**问题**：当 $d_k$ 很大时，点积的方差也很大。

假设 $Q, K$ 的元素独立同分布，均值为 0，方差为 1：

$$
\text{Var}(Q \cdot K) = \text{Var}\left(\sum_{i=1}^{d_k} q_i k_i\right) = d_k
$$

标准差为 $\sqrt{d_k}$。缩放后：

$$
\text{Var}\left(\frac{Q \cdot K}{\sqrt{d_k}}\right) = 1
$$

**效果**：
- 防止 softmax 进入饱和区（梯度接近 0）
- 稳定训练，加快收敛

#### 代码实现
```python
attn_scaled = attn * (1.0 / math.sqrt(k.size(-1)))  # 除以 sqrt(64) = 8
```

---

### Step 6: 因果掩码（Causal Masking）

#### 🎓 比喻
戴上**眼罩**，只能看到已经发言过的人，不能偷看未来的答案！

#### 📐 数学原理

创建下三角掩码矩阵 $\mathbf{M} \in \{0, 1\}^{T \times T}$：

$$
\mathbf{M} = \begin{bmatrix}
1 & 0 & 0 & \cdots & 0 \\
1 & 1 & 0 & \cdots & 0 \\
1 & 1 & 1 & \cdots & 0 \\
\vdots & \vdots & \vdots & \ddots & \vdots \\
1 & 1 & 1 & \cdots & 1
\end{bmatrix}
$$

应用掩码：
$$
\mathbf{S}_{\text{masked}} = \mathbf{S}_{\text{scaled}} + (1 - \mathbf{M}) \cdot (-\infty)
$$

或者：
$$
S_{\text{masked}, ij} = \begin{cases}
S_{\text{scaled}, ij} & \text{if } j \leq i \\
-\infty & \text{if } j > i
\end{cases}
$$

#### 💡 为什么需要？

**自回归生成**：预测下一个词时，只能依赖**已生成的词**，不能看到未来。

$$
P(w_t | w_1, w_2, \ldots, w_{t-1})
$$

#### 🔍 示例

```
原始分数：         掩码后：
[58.3  ?    ?  ]   [58.3  -∞   -∞ ]
[45.2 62.1  ?  ] → [45.2  62.1 -∞ ]
[12.4 38.7 55.9]   [12.4  38.7 55.9]
```

#### 代码实现
```python
# 创建因果掩码（只在初始化时创建一次）
self.register_buffer("bias", torch.tril(torch.ones(1024, 1024))
                            .view(1, 1, 1024, 1024))

# 应用掩码
attn_masked = attn_scaled.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
```

---

### Step 7: Softmax 归一化

#### 🎓 比喻
把相关度转换成**时间分配比例**，总和 = 100%。

#### 📐 数学原理

对每一行应用 softmax：

$$
\mathbf{A}_{i,:} = \text{softmax}(\mathbf{S}_{\text{masked}, i,:}) = \frac{\exp(\mathbf{S}_{\text{masked}, i,:})}{\sum_{k} \exp(S_{\text{masked}, ik})}
$$

具体地：
$$
A_{ij} = \frac{\exp(S_{\text{masked}, ij})}{\sum_{k=1}^{T} \exp(S_{\text{masked}, ik})}
$$

**性质**：
- $A_{ij} \in [0, 1]$
- $\sum_{j=1}^{T} A_{ij} = 1$（每行和为 1）
- $\mathbf{A} \in \mathbb{R}^{T \times T}$ 是概率分布矩阵

#### 🔍 示例

```
掩码后：              Softmax 后（注意力权重）：
[58.3  -∞   -∞ ]     [1.000  0.000  0.000]
[45.2  62.1 -∞ ] →   [0.000  1.000  0.000]
[12.4  38.7 55.9]    [0.000  0.001  0.999]
```

实际情况（数值更真实）：
```
[58.3  -∞   -∞ ]     [1.000  0.000  0.000]
[45.2  62.1 -∞ ] →   [0.000  1.000  0.000]
[12.4  38.7 55.9]    [0.000  0.122  0.878]
```

#### 💡 softmax 的性质

1. **温度调节**：可以通过温度参数 $\tau$ 控制分布的"锐利度"
   $$
   \text{softmax}(x/\tau)
   $$
   - $\tau \to 0$：接近 one-hot（确定性）
   - $\tau \to \infty$：接近均匀分布（随机性）

2. **数值稳定性**：实际计算时减去最大值
   $$
   \text{softmax}(x_i) = \frac{\exp(x_i - \max(x))}{\sum_j \exp(x_j - \max(x))}
   $$

#### 代码实现
```python
attn_weights = F.softmax(attn_masked, dim=-1)
```

---

### Step 8: Dropout（训练时）

#### 📐 原理

$$
\mathbf{A}_{\text{dropout}} = \text{Dropout}(\mathbf{A}, p=0.1)
$$

随机将 10% 的注意力权重置为 0，并缩放剩余值。

#### 💡 作用
- **防止过拟合**：强制模型不过度依赖特定 token
- **集成效果**：类似训练多个子网络

#### 代码实现
```python
attn_dropout = self.attn_dropout(attn_weights)  # p=0.1
```

---

### Step 9: 加权求和 Value

#### 🎓 比喻
根据注意力比例，**吸收其他人的知识**。

#### 📐 数学原理

$$
\mathbf{O} = \mathbf{A} \mathbf{V} \in \mathbb{R}^{T \times 64}
$$

对于第 $i$ 个 token：
$$
\mathbf{O}_i = \sum_{j=1}^{T} A_{ij} \mathbf{V}_j
$$

这是 Value 向量的**加权平均**，权重由注意力决定。

#### 🔍 示例

假设 token 2 ("cat") 的注意力权重为 `[0.3, 0.7, 0.0]`：

$$
\mathbf{O}_2 = 0.3 \times \mathbf{V}_1 + 0.7 \times \mathbf{V}_2 + 0.0 \times \mathbf{V}_3
$$

意义：
- **30%** 来自 "The" 的信息（定冠词修饰）
- **70%** 来自 "cat" 自己的信息
- **0%** 来自 "sat"（未来词，被掩盖）

#### 💡 信息流动

Self-Attention 实现了**动态路由**：
- 不同 token 根据内容相关性自适应地交换信息
- 不像 CNN 的固定感受野或 RNN 的顺序传播

#### 代码实现
```python
# (B, nh, T, T) @ (B, nh, T, 64) -> (B, nh, T, 64)
output = attn_dropout @ v
```

---

### Step 10: 多头拼接（Concatenation）

#### 🎓 比喻
12 个讨论组分别得出结论，现在**合并成一份完整报告**。

#### 📐 数学原理

$$
\text{MultiHead}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Concat}(\mathbf{O}^{(1)}, \mathbf{O}^{(2)}, \ldots, \mathbf{O}^{(12)}) \mathbf{W}_O
$$

其中：
- $\mathbf{O}^{(i)} \in \mathbb{R}^{T \times 64}$（第 $i$ 个头的输出）
- $\text{Concat}(\cdot) \in \mathbb{R}^{T \times 768}$（拼接所有头）
- $\mathbf{W}_O \in \mathbb{R}^{768 \times 768}$（输出投影矩阵）

**完整公式**：

$$
\begin{align}
\mathbf{O}^{(i)} &= \text{Attention}(\mathbf{Q}^{(i)}, \mathbf{K}^{(i)}, \mathbf{V}^{(i)}) \\
&= \text{softmax}\left(\frac{\mathbf{Q}^{(i)} (\mathbf{K}^{(i)})^T}{\sqrt{d_k}}\right) \mathbf{V}^{(i)}
\end{align}
$$

#### 代码实现
```python
# 转置回来并拼接：(B, nh, T, 64) -> (B, T, nh, 64) -> (B, T, 768)
y = output.transpose(1, 2).contiguous().view(B, T, C)

# 输出投影
y = self.c_proj(y)  # Linear(768 -> 768)
y = self.resid_dropout(y)
```

---

### Step 11: 残差连接 1

#### 🎓 比喻
把**新学到的知识**加到**原始笔记**上。

#### 📐 数学原理

$$
\mathbf{X}_{\text{attn}} = \mathbf{X} + \text{MultiHeadAttention}(\text{LayerNorm}(\mathbf{X}))
$$

#### 💡 为什么重要？

**梯度流动**：反向传播时

$$
\frac{\partial \mathbf{X}_{\text{attn}}}{\partial \mathbf{X}} = \mathbf{I} + \frac{\partial \text{Attn}}{\partial \mathbf{X}}
$$

始终有**恒等映射**，梯度至少为 1，不会消失！

**深度网络训练**：
- 论文《Deep Residual Learning》证明残差连接可以训练上百层网络
- GPT-3 有 96 层，没有残差连接根本无法训练

#### 🔍 可视化

```
输入 X ────────────────────────┐
  │                             │
  └─> LayerNorm -> Attention ───┼─> 输出
                                 加法
```

#### 代码实现
```python
x = x + self.attn(self.ln_1(x))
```

---

## Part 2: Feed-Forward Network

### 🎯 核心思想

**MLP（多层感知机）** 对每个 token **独立处理**，进一步细化表示。

### 整体结构

$$
\text{FFN}(\mathbf{x}) = \text{GELU}(\mathbf{x} \mathbf{W}_1 + \mathbf{b}_1) \mathbf{W}_2 + \mathbf{b}_2
$$

其中：
- $\mathbf{W}_1 \in \mathbb{R}^{768 \times 3072}$（扩展 4 倍）
- $\mathbf{W}_2 \in \mathbb{R}^{3072 \times 768}$（压缩回来）

---

### Step 12: Layer Normalization 2

再次标准化，准备进入 MLP。

$$
\mathbf{X}_{\text{norm}} = \text{LayerNorm}(\mathbf{X}_{\text{attn}})
$$

---

### Step 13: 第一层线性变换 + GELU 激活

#### 🎓 比喻
**发散思维**：从 768 个想法扩展到 3072 个！

#### 📐 数学原理

**线性变换**：
$$
\mathbf{H} = \mathbf{X}_{\text{norm}} \mathbf{W}_1 + \mathbf{b}_1 \in \mathbb{R}^{T \times 3072}
$$

**GELU 激活**：
$$
\text{GELU}(x) = x \cdot \Phi(x)
$$

其中 $\Phi(x)$ 是标准正态分布的累积分布函数（CDF）。

**近似计算**：
$$
\text{GELU}(x) \approx 0.5x \left(1 + \tanh\left[\sqrt{\frac{2}{\pi}} \left(x + 0.044715 x^3\right)\right]\right)
$$

或更简单的近似：
$$
\text{GELU}(x) \approx x \sigma(1.702x)
$$

其中 $\sigma$ 是 sigmoid 函数。

#### 📊 GELU vs ReLU

| 激活函数 | 公式 | 特点 |
|---------|------|------|
| **ReLU** | $\max(0, x)$ | 硬截断，$x < 0$ 时梯度为 0 |
| **GELU** | $x \Phi(x)$ | 平滑，有负值，性能更好 |

**GELU 的优势**：
- **平滑可导**：没有 ReLU 的尖锐转折点
- **非单调**：$x < 0$ 时有小的负值，保留部分信息
- **随机正则**：可以看作随机应用 Dropout 的期望

#### 可视化对比

```
ReLU:     GELU:
  │         ╱
  │       ╱
  │     ╱
──┼──   ┼────
  │     ╱
```

#### 代码实现
```python
class MLP(nn.Module):
    def __init__(self, config):
        self.c_fc = nn.Linear(768, 4 * 768)  # 768 -> 3072
        self.gelu = nn.GELU()

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        return x
```

---

### Step 14: 第二层线性变换

#### 🎓 比喻
**收敛总结**：从 3072 个想法浓缩成 768 个精华。

#### 📐 数学原理

$$
\mathbf{X}_{\text{mlp}} = \text{GELU}(\mathbf{H}) \mathbf{W}_2 + \mathbf{b}_2 \in \mathbb{R}^{T \times 768}
$$

#### 💡 为什么扩展 4 倍？

1. **表达能力**：
   - 直接 $768 \to 768$ 是线性变换，表达能力有限
   - $768 \to 3072 \to 768$ 形成"瓶颈"，强制学习抽象特征

2. **过参数化**：
   - 中间层参数多，优化更容易
   - 最终压缩，保证输出维度不变

3. **经验法则**：
   - Transformer 论文使用 4 倍扩展
   - 后续研究尝试过 1-8 倍，4 倍效果最好

#### 代码实现
```python
self.c_proj = nn.Linear(4 * 768, 768)
x = self.c_proj(x)
x = self.dropout(x)
```

---

### Step 15: 残差连接 2

#### 📐 数学原理

$$
\mathbf{X}_{\text{out}} = \mathbf{X}_{\text{attn}} + \text{FFN}(\text{LayerNorm}(\mathbf{X}_{\text{attn}}))
$$

**完整的 Block 计算**：

$$
\begin{align}
\mathbf{X}' &= \mathbf{X} + \text{Attn}(\text{LN}(\mathbf{X})) \\
\mathbf{X}'' &= \mathbf{X}' + \text{FFN}(\text{LN}(\mathbf{X}'))
\end{align}
$$

#### 代码实现
```python
x = x + self.mlp(self.ln_2(x))
```

---

## 关键技术细节

### 1. Pre-Norm vs Post-Norm

**GPT-2 使用 Pre-Norm**（LayerNorm 在子层之前）：

```python
# Pre-Norm（GPT-2）
x = x + attn(layer_norm(x))

# Post-Norm（原始 Transformer）
x = layer_norm(x + attn(x))
```

**Pre-Norm 的优势**：
- 训练更稳定
- 不需要学习率 warm-up
- 适合深层网络

### 2. Dropout 位置

GPT-2 在三个地方使用 Dropout（$p=0.1$）：
1. Attention 权重之后
2. Attention 输出投影之后
3. MLP 输出之后

### 3. 权重初始化

**特殊的残差投影初始化**：

$$
\mathbf{W}_{\text{residual}} \sim \mathcal{N}\left(0, \frac{0.02}{\sqrt{2 \times n_{\text{layer}}}}\right)
$$

对于 12 层：标准差 = $\frac{0.02}{\sqrt{24}} \approx 0.004$

**目的**：防止深层网络中残差路径的方差爆炸。

### 4. 权重共享

GPT-2 的 Token Embedding 和输出层共享权重：

```python
self.transformer.wte.weight = self.lm_head.weight
```

**好处**：
- 减少参数量（50257 × 768 ≈ 38M 参数）
- 改善性能（Weight Tying）

---

## 完整数学推导

### 单个 Transformer Block 的完整前向传播

**输入**：$\mathbf{X} \in \mathbb{R}^{T \times d}$，其中 $T$ = 序列长度，$d = 768$

**Step 1-2：Attention 部分**

$$
\begin{align}
\mathbf{X}_1 &= \text{LayerNorm}(\mathbf{X}) \\
\mathbf{Q}, \mathbf{K}, \mathbf{V} &= \mathbf{X}_1 \mathbf{W}_{QKV}, \quad \text{split into 3} \\
\mathbf{Q}^{(i)}, \mathbf{K}^{(i)}, \mathbf{V}^{(i)} &= \text{reshape}(\mathbf{Q}, \mathbf{K}, \mathbf{V}), \quad i=1,\ldots,12 \\
\mathbf{S}^{(i)} &= \frac{\mathbf{Q}^{(i)} (\mathbf{K}^{(i)})^T}{\sqrt{64}} \\
\mathbf{S}_{\text{mask}}^{(i)} &= \mathbf{S}^{(i)} + (1 - \mathbf{M}) \cdot (-\infty) \\
\mathbf{A}^{(i)} &= \text{softmax}(\mathbf{S}_{\text{mask}}^{(i)}) \\
\mathbf{O}^{(i)} &= \mathbf{A}^{(i)} \mathbf{V}^{(i)} \\
\mathbf{O} &= \text{Concat}(\mathbf{O}^{(1)}, \ldots, \mathbf{O}^{(12)}) \mathbf{W}_O \\
\mathbf{X}_2 &= \mathbf{X} + \mathbf{O}
\end{align}
$$

**Step 3-4：MLP 部分**

$$
\begin{align}
\mathbf{X}_3 &= \text{LayerNorm}(\mathbf{X}_2) \\
\mathbf{H} &= \text{GELU}(\mathbf{X}_3 \mathbf{W}_1 + \mathbf{b}_1) \\
\mathbf{M} &= \mathbf{H} \mathbf{W}_2 + \mathbf{b}_2 \\
\mathbf{X}_{\text{out}} &= \mathbf{X}_2 + \mathbf{M}
\end{align}
$$

**输出**：$\mathbf{X}_{\text{out}} \in \mathbb{R}^{T \times 768}$

### 堆叠 12 层

$$
\mathbf{X}_0 = \text{Embedding} + \text{PositionalEncoding}
$$

$$
\mathbf{X}_{\ell} = \text{TransformerBlock}_{\ell}(\mathbf{X}_{\ell-1}), \quad \ell = 1, 2, \ldots, 12
$$

$$
\mathbf{Y} = \text{LayerNorm}(\mathbf{X}_{12})
$$

$$
\text{logits} = \mathbf{Y} \mathbf{W}_{\text{lm\_head}}^T \in \mathbb{R}^{T \times 50257}
$$

---

## 参数量与计算复杂度分析

### 单个 Transformer Block 的参数

| 组件 | 参数矩阵 | 形状 | 参数量 |
|------|----------|------|--------|
| **Attention QKV** | $\mathbf{W}_{QKV}$ | $(768, 2304)$ | 1,769,472 |
| **Attention QKV Bias** | $\mathbf{b}_{QKV}$ | $(2304)$ | 2,304 |
| **Attention Output** | $\mathbf{W}_O$ | $(768, 768)$ | 589,824 |
| **Attention Output Bias** | $\mathbf{b}_O$ | $(768)$ | 768 |
| **MLP Layer 1** | $\mathbf{W}_1$ | $(768, 3072)$ | 2,359,296 |
| **MLP Layer 1 Bias** | $\mathbf{b}_1$ | $(3072)$ | 3,072 |
| **MLP Layer 2** | $\mathbf{W}_2$ | $(3072, 768)$ | 2,359,296 |
| **MLP Layer 2 Bias** | $\mathbf{b}_2$ | $(768)$ | 768 |
| **LayerNorm 1** | $\gamma_1, \beta_1$ | $(768) \times 2$ | 1,536 |
| **LayerNorm 2** | $\gamma_2, \beta_2$ | $(768) \times 2$ | 1,536 |
| **总计** | | | **7,087,872** |

**每个 Block ≈ 7.09M 参数**

### GPT-2 (small) 总参数量

| 组件 | 参数量 |
|------|--------|
| Token Embedding | $50257 \times 768 = 38,597,376$ |
| Position Embedding | $1024 \times 768 = 786,432$ |
| 12 × Transformer Blocks | $12 \times 7,087,872 = 85,054,464$ |
| Final LayerNorm | $768 \times 2 = 1,536$ |
| **总计** | **124,439,808 ≈ 124M** |

（注：Token Embedding 和 LM Head 共享权重，不重复计算）

### 计算复杂度

**Self-Attention 的时间复杂度**：

$$
\mathcal{O}(T^2 d + T d^2)
$$

- $T^2 d$：计算注意力分数矩阵（$T \times T$ 矩阵，每个元素需要 $d$ 次乘法）
- $T d^2$：Q, K, V 的线性变换

**MLP 的时间复杂度**：

$$
\mathcal{O}(T d^2)
$$

**单个 Block 总复杂度**：

$$
\mathcal{O}(T^2 d + T d^2)
$$

**关键瓶颈**：
- 当 $T$ 很大时（长序列），$T^2 d$ 项主导
- 这是 Transformer 处理长序列的主要限制

**改进方法**：
- Sparse Attention（稀疏注意力）
- Linear Attention（线性注意力）
- Flash Attention（优化内存访问）

---

## 为什么这样设计？

### 1. 为什么是 12 个头？

**经验法则**：
- 头数 = $\frac{d_{\text{model}}}{\text{head\_dim}}$
- GPT-2：$\frac{768}{64} = 12$

**trade-off**：
- 更多头：捕捉更多模式，但每个头维度更小
- 更少头：每个头维度更大，但模式单一

**实验结果**：
- 8-16 个头效果都不错
- 64 维是个甜蜜点（足够表达，又不过大）

### 2. 为什么 MLP 扩展 4 倍？

**理论分析**（Mixture of Experts 视角）：
- MLP 可以看作学习输入的非线性变换
- 4 倍扩展 ≈ 4 倍的"专家"容量

**实验验证**：
| 扩展倍数 | 参数量 | 性能（PPL） |
|----------|--------|-------------|
| 1x | 少 | 差 |
| 2x | 中等 | 中等 |
| 4x | 标准 | **最好** |
| 8x | 多 | 过拟合 |

### 3. 为什么需要残差连接？

**数学证明**（简化版）：

假设没有残差：
$$
\mathbf{X}_L = f_L(f_{L-1}(\cdots f_1(\mathbf{X}_0)))
$$

梯度：
$$
\frac{\partial \mathcal{L}}{\partial \mathbf{X}_0} = \frac{\partial \mathcal{L}}{\partial \mathbf{X}_L} \prod_{i=1}^{L} \frac{\partial f_i}{\partial \mathbf{X}_{i-1}}
$$

如果 $\left\|\frac{\partial f_i}{\partial \mathbf{X}_{i-1}}\right\| < 1$，连乘 12 次后梯度接近 0！

**有残差**：
$$
\mathbf{X}_{\ell} = \mathbf{X}_{\ell-1} + f_{\ell}(\mathbf{X}_{\ell-1})
$$

梯度：
$$
\frac{\partial \mathbf{X}_{\ell}}{\partial \mathbf{X}_{\ell-1}} = \mathbf{I} + \frac{\partial f_{\ell}}{\partial \mathbf{X}_{\ell-1}}
$$

始终有恒等项 $\mathbf{I}$，梯度不会消失！

### 4. 为什么 Pre-Norm 更好？

**梯度稳定性**：

Pre-Norm：
$$
\mathbf{X}_{\ell} = \mathbf{X}_{\ell-1} + f(\text{LN}(\mathbf{X}_{\ell-1}))
$$

Post-Norm：
$$
\mathbf{X}_{\ell} = \text{LN}(\mathbf{X}_{\ell-1} + f(\mathbf{X}_{\ell-1}))
$$

**Pre-Norm 优势**：
- 残差路径直接相连，梯度流畅
- 每个子层输入已归一化，数值稳定

**实验**：
- Pre-Norm：可以不用 warm-up，直接大学习率
- Post-Norm：需要 warm-up，否则训练不稳定

### 5. 为什么 GELU 比 ReLU 好？

**理论**：GELU 是 Dropout、Zoneout 和 ReLU 的期望近似

$$
\text{GELU}(x) = x \cdot P(\text{保留}) = x \Phi(x)
$$

**实验**（BERT 论文）：
| 激活函数 | GLUE Score |
|----------|------------|
| ReLU | 80.3 |
| GELU | **82.1** |

**解释**：
- GELU 平滑，优化更容易
- 保留小的负值，信息损失少

---

## 可视化总结

### 信息流动图

```
Token 1: "The"    Token 2: "cat"    Token 3: "sat"
   [768]             [768]              [768]
     ↓                 ↓                  ↓
┌─────────────────────────────────────────────┐
│          Layer Normalization 1              │
└─────────────────────────────────────────────┘
     ↓                 ↓                  ↓
┌─────────────────────────────────────────────┐
│   Multi-Head Self-Attention (12 heads)      │
│                                             │
│   "The" ←─ 关注自己 (100%)                  │
│   "cat" ←─ 关注 "The"(30%) + 自己(70%)      │
│   "sat" ←─ 关注所有前面的词                 │
└─────────────────────────────────────────────┘
     ↓                 ↓                  ↓
   [768]             [768]              [768]
     ↓                 ↓                  ↓
   [+ 残差连接]
     ↓                 ↓                  ↓
┌─────────────────────────────────────────────┐
│          Layer Normalization 2              │
└─────────────────────────────────────────────┘
     ↓                 ↓                  ↓
┌─────────────────────────────────────────────┐
│              MLP (FFN)                      │
│         768 → 3072 → 768                    │
│         (独立处理每个 token)                │
└─────────────────────────────────────────────┘
     ↓                 ↓                  ↓
   [+ 残差连接]
     ↓                 ↓                  ↓
   [768]             [768]              [768]
     ↓                 ↓                  ↓
   传给下一个 Block...
```

### 注意力模式示例

**语法关系（某个头）**：
```
       The   cat   sat   on
The    ██    □     □     □     (关注自己)
cat    ███   ████  □     □     (主要关注自己和定冠词)
sat    █     ████  ███   □     (关注主语"cat")
on     □     ███   ████  ███   (关注动词"sat")
```

**语义相似性（另一个头）**：
```
       The   cat   sat   on
The    ███   ██    □     □
cat    ██    ████  □     □
sat    □     ██    ████  □
on     □     █     ███   ████
```

---

## 总结

### 核心要点

1. **Self-Attention**：
   - 通过 Q, K, V 机制让 token 交换信息
   - Softmax 归一化后的权重表示"关注度"
   - 多头并行捕捉不同模式

2. **Feed-Forward**：
   - 对每个 token 独立的非线性变换
   - 4 倍扩展增加表达能力

3. **辅助机制**：
   - **Residual**：梯度高速公路，防止消失
   - **LayerNorm**：稳定训练，加速收敛
   - **Masking**：保证自回归生成
   - **Dropout**：防止过拟合

### 设计哲学

| 特性 | 传统 RNN/LSTM | Transformer |
|------|---------------|-------------|
| **并行性** | 串行处理 | 完全并行 ✅ |
| **长距离依赖** | 梯度消失 | 直接连接 ✅ |
| **计算复杂度** | $O(T)$ | $O(T^2)$ ⚠️ |
| **可解释性** | 黑盒 | 注意力可视化 ✅ |
| **灵活性** | 固定结构 | 多头多样性 ✅ |

### 关键数字（GPT-2 small）

- **层数**：12
- **头数**：12
- **维度**：768
- **MLP 扩展**：4x (3072)
- **参数**：124M
- **序列长度**：1024

---

## 扩展阅读

1. **原始论文**：
   - [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017)
   - [Language Models are Unsupervised Multitask Learners](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2, Radford et al., 2019)

2. **深入理解**：
   - [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
   - [The Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/)

3. **优化技术**：
   - Flash Attention (Dao et al., 2022)
   - Sparse Transformers (Child et al., 2019)

---

**本文档基于**：[Transformer Explainer](https://github.com/poloclub/transformer-explainer) 项目

**交互式体验**：http://poloclub.github.io/transformer-explainer

**贡献者**：Georgia Institute of Technology, Polo Club of Data Science
