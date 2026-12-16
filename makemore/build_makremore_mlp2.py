import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt # for making figures

# 모든 단어 읽어오기
words = open('makemore/names.txt', 'r').read().splitlines() # r은 읽기 모드 .read() 파일 전체 다 읽어오기 .splitlines() 줄바꿈 단위로 리스트로 나누기
# print(words[:8])
# print(len(words))

# 문자 사전과 숫자 대응 관계 구축하기
chars = ['.'] + sorted(list(set(''.join(words)))) 
stoi = {s:i for i, s in enumerate(chars)} # enumerate() 묶음 데이터에서 인덱스와 값을 동시에 꺼내주는 함수
itos = {i:s for s, i in stoi.items()}
vocab_size = len(itos)
# print(itos)
# print(vocab_size)

# 데이터셋 만들기
block_size = 3

def build_dataset(words):
    X, Y = [], []

    for w in words:
        context = [0] * block_size
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]

    X = torch.tensor(X)
    Y = torch.tensor(Y)
    # print(X.shape, Y.shape)
    return X, Y

import random
random.seed(42)
random.shuffle(words)
n1 = int(0.8*len(words))
n2 = int(0.9*len(words))

Xtr, Ytr = build_dataset(words[:n1]) # 80%
Xdev, Ydev = build_dataset(words[n1:n2]) # 10%
Xte, Yte = build_dataset(words[n2:]) # 10%

# MLP_revisited
n_embd = 10 # 임베딩 벡터 문자 차원
n_hidden = 200 # MLP 히든 레이어 뉴런 갯수

g = torch.Generator().manual_seed(2147483647) # 재현성을 위해서
C = torch.randn((vocab_size, n_embd), generator=g)
W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * (5/3)/(n_embd * block_size)**0.5 # Kaiming init
# b1 = torch.randn(n_hidden, generator=g) * 0.01
W2 = torch.randn((n_hidden, vocab_size), generator=g) * 0.01
b2 = torch.randn(vocab_size, generator=g) * 0

bngain = torch.ones((1, n_hidden)) # (1, n_hidden) 크기의 행렬을 만들고 값을 1로 채움
bnbias = torch.zeros((1, n_hidden)) # (1, n_hidden) 크기의 행렬을 만들고 값을 0로 채움
bnmean_running = torch.zeros((1, n_hidden))
bnstd_running = torch.ones((1, n_hidden))

parameters = [C, W1, W2, b2, bngain, bnbias]
print(sum(p.nelement() for p in parameters)) # 전체 파라미터의 수
for p in parameters:
    p.requires_grad = True

# x = torch.randn(1000, 10) # 평균 0, 표준편차가 1인 1000행 10열 데이터
# w = torch.randn(10, 200) # 평균 0, 표준편차가 1인 10행 200열 데이터
# y = x @ w # 1000행 200열
# print(x.mean(), x.std()) # 평균과 표준편차 출력 
# print(y.mean(), y.std()) # 행렬 곱을 마친 y 평균과 표준 편차 출력
# plt.figure(figsize=(20, 5)) # 길이 20, 5 창 생성
# plt.subplot(121) # 1행 2열로 나눈 뒤, 1번째(좌측) 선택
# plt.hist(x.view(-1).tolist(), 50, density=True) # 1차원으로 펼침(view), list 형태로 바꾸고, 50개 구간으로 나누고, 확률 밀도로 바꾸고, 막대그래프(히스토그램)을 그림
# plt.subplot(122) # 1행 2열로 나눈 뒤, 2번째(우측) 선택
# plt.hist(y.view(-1).tolist(), 50, density=True) # 1차원으로 펼침(view), list 형태로 바꾸고, 50개 구간으로 나누고, 확률 밀도로 바꾸고, 막대그래프(히스토그램)을 그림

# same optimization as last time
max_steps = 200000
batch_size = 32
lossi = [] # 매 스텝마다 계산된 손실값

for i in range(max_steps):

    # 미니배치 구성
    ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
    Xb, Yb = Xtr[ix], Ytr[ix] # batch X, Y

    # 순전파
    emb = C[Xb] 
    embcat = emb.view(emb.shape[0], -1) # 차원에 맞게 이어붙이기
    hpreact = embcat @ W1 # hpreact = hidden pre-activation 활성화 함수 이전 은닉층 값, 편향은 배치 정규화가 담당하기 때문에 삭제
    bnmeani = hpreact.mean(0, keepdim=True)
    bnstdi = hpreact.std(0, keepdim=True)
    hpreact = bngain * (hpreact -bnmeani) / bnstdi + bnbias
    h = torch.tanh(hpreact)
    logits = h @ W2 + b2
    loss = F.cross_entropy(logits, Yb)

    with torch.no_grad():
        bnmean_running = 0.999 * bnmean_running + 0.001 * bnmeani
        bnstd_running = 0.999 * bnstd_running + 0.001 * bnstdi

    # 역전파
    for p in parameters:
        p.grad = None
    loss.backward()

    # 업데이트
    lr = 0.1 if i < 100000 else 0.01
    for p in parameters:
        p.data += -lr*p.grad

    # 상태 추적
    if i % 10000 == 0:
        print(f'{i:7d}/{max_steps:7d}: {loss.item():.4f}')
    lossi.append(loss.log10().item())

# plt.hist(h.view(-1).tolist(), 50);
# plt.show()
# plt.plot(lossi)
# plt.show()
# plt.figure(figsize=(20, 10))
# plt.imshow(h.abs() > 0.99, cmap='gray', interpolation='nearest')

# calibrate the batch norm at the end of training 학습이 끝난 시점에 배치 정규화를 보정한다
with torch.no_grad():
    # pass the training set through
    emb = C[Xtr]
    embcat = emb.view(emb.shape[0], -1)
    hpreact = embcat @ W1
    # measure the mean/std over the entire training set 전체 데이터의 평균/표준편차 측정
    bnmean = hpreact.mean(0, keepdim=True)
    bnstd = hpreact.std(0, keepdim=True)

@torch.no_grad()
def split_loss(split):
    x, y = {
        'train': (Xtr, Ytr),
        'val': (Xdev, Ydev),
        'test': (Xte, Yte),
    }[split]
    emb = C[x]
    embcat = emb.view(emb.shape[0], -1)
    hpreact = embcat @ W1
    hpreact = bngain * (hpreact - bnmean) / bnstd + bnbias
    h = torch.tanh(embcat @ W1)
    logits = h @ W2 + b2
    loss = F.cross_entropy(logits, y)
    print(split, loss.item())

split_loss('train')
split_loss('val')

# # sample the model
# g = torch.Generator().manual_seed(2147483647)

# for _ in range(20):

#     out = []
#     context = [0] * block_size
#     while True:
#         emb = C[torch.tensor([context])]
#         h = torch.tanh(emb.view(1, -1) @ W1)
#         logits = h @ W2 + b2
#         probs = F.softmax(logits, dim=1)
#         ix = torch.multinomial(probs, num_samples=1, generator=g).item()
#         context = context[1:] + [ix]
#         out.append(ix)
#         if ix == 0:
#             break
# print(''.join(itos[i] for i in out)) # decode and print the generated word


class Linear:

    def __init__(self, fan_in, fan_out, bias=True):
        self.weight = torch.randn((fan_in, fan_out), generator=g) / fan_in**0.5
        self.bias = torch.zeros(fan_out) if bias else None

    def __call__(self, x):
        self.out = x @ self.weight
        if self.bias is not None:
            self.out += self.bias
        return self.out

    def parameters(self):
        return [self.weight] + ([] if self.bias is None else [self.bias])

class BatchNormid:

    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        self.training = True
        # parameters (trained with backprop)
        self.gamma = torch.ones(dim)
        self.beta = torch.zeros(dim)
        # buffers (trained with a runing 'momentum update')
        self.running_mean = torch.zeros(dim)
        self.running_var = torch.ones(dim)

    def __call__(self, x):
        # calculate the forward pass
        if self.training:
            xmean = x.mean(0, keepdim=True) # batch mean
            xvar = x.var(0, keepdim=True, unbiased=True) # batch variance
        else:
            xmean = self.running_mean
            xvar = self.running_var
        xhat = (x - xmean) / torch.sqrt(xvar + self.eps) # normalize to unit variance
        self.out = self.gamma * xhat + self.beta
        # update the buffers
        if self.training:
            with torch.no_grad():
                self.running_mrean = (1 - self.momentum) * self.running_mean + self.momentum * xmean
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * xvar
        return self.out

    def parameters(self):
        return [self.gamma, self.beta]

class Tanh:
    def __call__(self, x):
        self.out = torch.tanh(x)
        return self.out
    def parameters(self):
        return []

n_embd = 10 # 글자 임베딩 벡터 차원
n_hidden = 100 # MLP 은닉층 뉴런 갯수
g = torch.Generator().manual_seed(2147483647) # 재현성 세팅

C = torch.randn((vocab_size, n_embd), generator=g)
layers = [
    Linear(n_embd * block_size, n_hidden), BatchNormid(n_hidden), Tanh(),
    Linear(           n_hidden, n_hidden), BatchNormid(n_hidden), Tanh(),
    Linear(           n_hidden, n_hidden), BatchNormid(n_hidden), Tanh(),
    Linear(           n_hidden, n_hidden), BatchNormid(n_hidden), Tanh(),
    Linear(           n_hidden, n_hidden), BatchNormid(n_hidden), Tanh(),
    Linear(           n_hidden, vocab_size), BatchNormid(vocab_size),
]

with torch.no_grad():
    # 마지막 층: 확신도 낮추기
    layers[-1].gamma *= 0.1
    # 중간 은닉층에는 보상 상수 곱해주기(Tanh)
    for layer in layers[:-1]:
        if isinstance(layer, Linear):
            layer.weight *= 5/3

parameters = [C] + [p for layer in layers for p in layer.parameters()]
print(sum(p.nelement() for p in parameters)) # 전체 파라미터 개수 출력
for p in parameters:
    p.requires_grad = True

max_steps = 200000
batch_size = 32
lossi = []
ud = []

for i in range(max_steps):

    # 미니 배치 구성
    ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
    Xb, Yb = Xtr[ix], Ytr[ix] # 배치 X, Y

    # 순전파
    emb = C[Xb]
    x = emb.view(emb.shape[0], -1)
    for layer in layers:
        x = layer(x)
    loss = F.cross_entropy(x, Yb)

    # 역전파
    for layer in layers:
        layer.out.retain_grad() 
    for p in parameters:
        p.grad = None
        loss.backward()

    # 업데이트
    lr = 0.1 if i < 100000 else 0.01
    for p in parameters:
        p.data += -lr * p.grad

    # 상태 추적
    if i % 10000 == 0:
        print(f'{i:7d}/{max_steps:7d}: {loss.item():.4f}')
    lossi.append(loss.log10().item())
    with torch.no_grad():
        ud.append([(lr*p.grad.std() / p.data.std()).log().item() for p in parameters]) # 가중치가 업데이트 되는 폭 확인하기 위함, 로그는 더 명확한 시각화를 위해
    break

# 히스토그램 시각화
plt.figure(figsize=(20, 4))
legends = []
for i, layer in enumerate(layers[:-1]):
    if isinstance(layer, Tanh):
        t = layer.out
        print('layer %d (%10s): mean %+.2f, std %.2f, saturated: %2.f%%' % (i, layer.__class__.__name__, t.mean(), t.std(), (t.abs() > 0.97).float().mean()*100))
        hy, hx = torch.histogram(t, density=True)
        plt.plot(hx[:-1].detach(), hy.detach())
        legends.append(f'layer {i} ({layer.__class__.__name__})')
plt.legend(legends)
plt.title('activation distribution')
    
plt.figure(figsize=(20, 4))
legends = []
for i, layer in enumerate(layers[:-1]):
    if isinstance(layer, Tanh):
        t = layer.out.grad
        print('layer %d (%10s): mean %+.2f, std %.2f, saturated: %2.f%%' % (i, layer.__class__.__name__, t.mean(), t.std(), (t.abs() > 0.97).float().mean()*100))
        hy, hx = torch.histogram(t, density=True)
        plt.plot(hx[:-1].detach(), hy.detach())
        legends.append(f'layer {i} ({layer.__class__.__name__})')
plt.legend(legends)
plt.title('gradient distribution')

plt.figure(figsize=(20, 4))
legends = []
for i,p in enumerate(parameters):
    t = p.grad
    if p.ndim == 2:
        print('가중치 %10s | 평균 %+f | 표준편차 %e | 기울기:데이터 비율 %e' % (tuple(p.shape), t.mean(), t.std(), t.std() / p.std()))
        hy, hx = torch.histogram(t, density=True)
        plt.plot(hx[:-1].detach(), hy.detach())
        legends.append(f'{i} {tuple(p.shape)}')
plt.legend(legends)
plt.title('weights gradient distribution')

plt.figure(figsize=(20, 4))
legends = []
for i,p in enumerate(parameters):
    if p.ndim == 2:
        plt.plot([ud[j][i] for j in range(len(ud))])
        legends.append('param %d' % i)
plt.plot([0, len(ud)], [-3, -3], 'k')
plt.legend(legends)