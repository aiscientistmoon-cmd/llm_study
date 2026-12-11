words = open('makemore/names.txt', 'r').read().splitlines()
# print(words[:10])
# print(len(words))
# print(min(len(w) for w in words))
# print(max(len(w) for w in words))

b = {}
for w in words:
    chs = ['<S>'] + list(w) + ['<E>']
    for ch1, ch2 in zip(chs, chs[1:]):
        bigram = (ch1, ch2)
        b[bigram] = b.get(bigram, 0) + 1
        # print(ch1, ch2)

a = sorted(b.items(), key = lambda kv: -kv[1]) # 람다 함수 선언, 매개변수는 kv, 리턴값은 -kv[1]. sorted(데이터, key = 규칙함수)

# for k,v in a:
#     print(k, v)

import torch

a = torch.zeros((3, 5), dtype=torch.int32)
a[1, 3] = 1
a[0, 0] = 5
# print(a)
# print(a.dtype)

N = torch.zeros((27, 27), dtype=torch.int32)
chars = sorted(list(set(''.join(words))))
# string to Integer 문자에서 숫자로
stoi = {s:i+1 for i, s in enumerate(chars)} # enumerate() 함수는 리스트에 들어있는 각 문자에 순서대로 인덱스를 부여 후 쌍으로 묶어줌
stoi['.'] = 0
# print(stoi) 
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        N[ix1, ix2] += 1

import matplotlib.pyplot as plt

# Integer to string 숫자에서 문자로
itos = {i:s for s,i in stoi.items()}

plt.figure(figsize=(16, 16)) # 16, 16은 인치
plt.imshow(N, cmap='Blues') # imshow는 image show의 약자, 파란색 계열 색상표

for i in range(27):
    for j in range(27):
        chstr = itos[i] + itos[j] # itos[0]+itos[0] = aa
        # 행렬은 i, j가 각 세로 가로. 그래프는 x, y가 각 가로 세로이기 때문에 i,j가 아니라 j,i로 해야함
        plt.text(j, i, chstr, ha="center", va="bottom", color="gray") # 중앙 하단에 회색으로 aa, ab, ac .... 등 기입
        plt.text(j, i, N[i,j].item(), ha="center", va="top", color="gray") # 중앙 상단에 회색으로 N[i,j] 등장 횟수 기입 

plt.axis('off')
# plt.show()

# print(N[0, :]) # print(N[0, :]), print(N[0:]) 0번째 행의 전부, 0번째 행부터 전부 이 차이

# 정규화하기 위해선 우선 실수형으로 변환해야 함
# p = N[0].float()
# p = p / p.sum()

# g = torch.Generator().manual_seed(2147483647)
# p = torch.rand(3, generator=g)
# p = p / p.sum()
# print(p)

# 멀티노미얼(multinomial) = 다항식, 다항의
# torch.multinomial(p, num_samples=100, replacement=True, generator=g) # replacement=True 복원 추출

"""
test = torch.multinomial(p, num_samples=100, replacement=True, generator=g)
test = list(test)
print(type(test))

test0 = 0
test1 = 0
test2 = 0

for i in test:
   
    if i == 0:
        test0 += 1
    elif i == 1:
        test1 += 1
    else:
        test2 += 1 

print("0: ", test0)
print("1: ", test1)
print("2: ", test2)
"""

# ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item() # ix = index
# print(itos[ix])

P = (N+1).float()
P = P / P.sum(1, keepdim=True) # 0은 행 번호를 바꿔가며 더함 즉 세로로 더함, 1은 열 번호를 바꿔가며 더함 즉 가로로 더함
g = torch.Generator().manual_seed(2147483647)

for i in range(10):
    ix = 0
    out = []
    while True:

        p = P[ix]
        # p = N[ix].float()
        # p = p / p.sum()
        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        out.append(itos[ix])
        if ix == 0:
            break
    #print(''.join(out))

# log(a+b+c) = log(a) + log(b) + log(c)
log_likelihood = 0.0
n = 0
for w in words[:3]:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        prob = P[ix1, ix2]
        logprob = torch.log(prob)
        log_likelihood += logprob
        n += 1
        #print(f'{ch1}{ch2}: {prob:.4f} {logprob:.4f}')

#print(f'{log_likelihood=}')
nll = -log_likelihood
#print(f'{nll=}')
#print(f'{nll/n}')

xs, ys = [], []

for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        xs.append(ix1)
        ys.append(ix2)

xs = torch.tensor(xs)
yx = torch.tensor(ys)
num = xs.nelement()
print('number of examples: ', num)

import torch.nn.functional as F

# 네트워크 초기화
g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27, 27), generator=g, requires_grad = True)

# 기울기 감소
for k in range(100):
    # 순전파
    xenc = F.one_hot(xs, num_classes=27).float() # xenc = x encoded의 약자 xs = [ 0,  5, 13, 13,  1 ] -> 5 x 27 행렬 생성
    logits = xenc @ W # @는 행렬 곱셈을 수행하는 연산자
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdims=True)
    # print(probs, probs.shape)
    # print(probs[0, 5], probs[1, 13], probs[2, 13], probs[3, 1], probs[4, 0])
    loss = -probs[torch.arange(num), ys].log().mean() + 0.01*(W**2).mean() # L2 정규화, 0.01*(W**2).mean()
    print(loss.item())

    # 역전파
    W.grad = None # 기울기를 0으로 설정하는 방법
    loss.backward()
    print(W.grad)
    W.data += -0.1 * W.grad

# 샘플링
for i in range(5):

    out = []
    ix = 0
    while True:

        # Before
        # p = P[ix]

        # Now
        xenc = F.one_hot(torch.tensor([ix]), num_classes=27).float()
        logits = xenc @ W 
        count = logits.exp()
        P = counts / counts.sum(1, keepdims=True)

        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        out.append(itos[ix])
        if ix == 0:
            break
    print(''.join(out))