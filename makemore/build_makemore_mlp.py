import torch
import torch.nn.functional as F
import matplotlib .pyplot as plt

words = open('makemore/names.txt', 'r').read().splitlines()
# print(words[:8])
# print(len(words))

# build the vocabulary of characters and mappings to/from integers
chars = ['.'] + sorted(list(set(''.join(words))))
stoi = {s:i for i,s in enumerate(chars)}
itos = {i:s for s,i in stoi.items()}
# print(itos)
block_size = 5 # 컨택스트 길이: 다음 글자 하나를 예측하기 위해 얼마나 많은 문자를 볼 것인가?

# build the dataset
def build_dataset(words):
    
    X, Y = [], []
    for w in words:

        # print(w)
        context = [0] * block_size
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            # print(''.join(itos[i] for i in context), '--->', itos[ix])
            context = context[1:] + [ix] # crop and append

    # 관례적으로 대문자는 상수로 쓰지만, 머신러닝에서 2차원 이상의 행렬을 나타낼 때도 대문자를 사용함
    X = torch.tensor(X)
    Y = torch.tensor(Y)
    # print(X.shape, Y.shape)
    return X, Y

import random
random.seed(42)
random.shuffle(words)
n1 = int(0.8*len(words))
n2 = int(0.9*len(words))

Xtr, Ytr = build_dataset(words[:n1])
Xdev, Ydev = build_dataset(words[n1:n2])
Xte, Yte = build_dataset(words[n2:])

# print(X, '\n' ,Y)
# print(X.shape, X.dtype, Y.shape, Y.dtype)
g = torch.Generator().manual_seed(2147483647)
C = torch.randn((27, 10), generator=g) # 임베딩 공간 정의
# print(C)
# print(C[5])
# print(F.one_hot(torch.tensor(5), num_classes=27).float() @ C)
# print(C[X])

# words[:5]는 총 32개. 최대 컨택스트 길이는 3. 각 문자의 정보는 차원 2개로 저장. (32, 3, 2)
W1 = torch.randn((50, 300), generator=g) # 컨택스트 길이가 3이고 각 문자는 2차원이라서 입력은 총 6개. 이 노드를 총 100개로 확장. 6 -> 100
b1 = torch.randn(300, generator=g)
# emb.view(32, 6) 차원 맞춰주기 이것과 같은게 torch.cat(torch.unbind(emb, 1), 1)
# view(-1,6) 에서 -1로 하면 자동으로 차원 수 맞춰줌
# b1는 차원이 (100)이라서 브로드 캐스팅을 통해 자동으로 (32, 100)로 맞춰짐
W2 = torch.randn(300, 27, generator=g)
b2 = torch.randn(27, generator=g)
parameters = [C, W1, b1, W2, b2]

for p in parameters:
    p.requires_grad = True

lre = torch.linspace(-3, 0, 1000)
lrs = 10**lre
lri = []
lossi = []
stepi = []

for i in range(200000):
    
    # 미니 배치
    ix = torch.randint(0, Xtr.shape[0], (128, )) # torch.randitn(low, high, size) 0부터 x 텐서 끝까지, 32행씩

    # 순전파
    emb = C[Xtr[ix]] # 학습 샘플을 벡터화한 상태 (32, 3, 2)
    h = torch.tanh(emb.view(-1, 50) @ W1 + b1) 
    logits = h @ W2 + b2 # logits은 출력층, 현재 입력 데이터 수는 32개이므로, 차원은 (32, 27)이 됨, 은닉층의 차원은 (32, 100)  h(32, 100) @ W(100, 27) = (32, 27)
    # counts = logits.exp()
    # prob = counts / counts.sum(1, keepdims=True) 
    # loss = -prob[torch.arange[32], Y].log().mean() # 32개 데이터에 대한 27개의 후보 중, Y(정답)에 해당하는 요소만 가져옴. 즉, 길이가 32인 1차원 벡터가 됨
    loss = F.cross_entropy(logits, Ytr[ix])
    # print(loss.item())

    # 역전파
    for p in parameters:
        p.grad = None
    loss.backward()

    # 업데이트
    # lr = lrs[i]
    if i < 150000:
        lr = 0.1 
    elif i < 180000:
        lr = 0.01
    else:
        lr = 0.001
    for p in parameters:
        p.data += -lr * p.grad

    # 상태 추적
    # lri.append(lre(i))
    stepi.append(i)
    lossi.append(loss.log10().item())

# plt.plot(stepi, lossi)
# plt.show()

def split_loss(X, Y):
    emb = C[X]
    h = torch.tanh(emb.view(-1, 50) @ W1 + b1) 
    logits = h @ W2 + b2 
    return F.cross_entropy(logits, Y)
    
print('Train', split_loss(Xtr, Ytr))
print('Val', split_loss(Xdev, Ydev))

# plt.figure(figsize=(8,8))
# plt.scatter(C[:,0].data, C[:,1].data, s=200)
# for i in range(C.shape[0]):
#     plt.text(C[i,0].item(), C[i,1].item(), itos[i], ha="center", va="center", color='white')
# plt.grid('minor')
# plt.show()

# sample from the model
"""
g = torch.Generator().manual_seed(2147483647 + 10)

for _ in range(20):
    out = []
    context = [0] * block_size
    while True:
        emb = C[torch.tensor([context])] # (1, block_size, d)
        h = torch.tanh(emb.view(1, -1) @ W1 + b1)
        logits = h @ W2 + b2
        probs = F.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        context = context[1:] + [ix]
        out.append(ix)
        if ix == 0:
            break

    print(''.join(itos[i] for i in out))
"""