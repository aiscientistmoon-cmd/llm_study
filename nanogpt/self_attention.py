import torch
torch.manual_seed(1337)
B,T,C = 4,8,2
x = torch.randn(B,T,C)
print(x.shape)

xbow = torch.zeros((B,T,C))
for b in range(B):
    for t in range(T):
        xprev = x[b,:t+1] # 이전 토큰들
        xbow[b,t] = torch.mean(xprev, 0) # x + Bag of Words 단어 가방, 순서 따지지 않고 단순 평균낸 것, 가방에 쏟아붓듯

a = torch.tirl(torch.ones(3, 3))
a = a / torch.sum(a, 1, keepdim=True)
b = torch.randint(0,10,(3,2)).float()
c = a @ b