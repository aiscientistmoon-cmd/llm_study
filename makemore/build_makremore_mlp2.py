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
b1 = torch.randn(n_hidden, generator=g) * 0.01
W2 = torch.randn((n_hidden, vocab_size), generator=g) * 0.01
b2 = torch.randn(vocab_size, generator=g) * 0

bngain = torch.ones((1, n_hidden)) # (1, n_hidden) 크기의 행렬을 만들고 값을 1로 채움
bnbias = torch.zeros((1, n_hidden)) # (1, n_hidden) 크기의 행렬을 만들고 값을 0로 채움

parameters = [C, W1, b1, W2, b2, bngain, bnbias]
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
    hpreact = embcat @ W1 + b1 # hpreact = hidden pre-activation 활성화 함수 이전 은닉층 값
    hpreact = bngain * (hpreact - hpreact.mean(0, keepdim=True)) / hpreact.std(0, keepdim=True) + bnbias
    h = torch.tanh(hpreact)
    logits = h @ W2 + b2
    loss = F.cross_entropy(logits, Yb)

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

@torch.no_grad()
def split_loss(split):
    x, y = {
        'train': (Xtr, Ytr),
        'val': (Xdev, Ydev),
        'test': (Xte, Yte),
    }[split]
    emb = C[x]
    embcat = emb.view(emb.shape[0], -1)
    hpreact = embcat @ W1 + b1
    hpreact = bngain * (hpreact - hpreact.mean(0, keepdim=True)) / hpreact.std(0, keepdim=True) + bnbias
    h = torch.tanh(embcat @ W1 + b1)
    logits = h @ W2 + b2
    loss = F.cross_entropy(logits, y)
    print(split, loss.item())

split_loss('train')
split_loss('val')

# sample the model
g = torch.Generator().manual_seed(2147483647)

for _ in range(20):

    out = []
    context = [0] * block_size
    while True:
        emb = C[torch.tensor([context])]
        h = torch.tanh(emb.view(1, -1) @ W1 + b1)
        logits = h @ W2 + b2
        probs = F.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        context = context[1:] + [ix]
        out.append(ix)
        if ix == 0:
            break
print(''.join(itos[i] for i in out)) # decode and print the generated word