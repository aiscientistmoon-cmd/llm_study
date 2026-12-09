import math
import numpy as np 
import matplotlib.pyplot as plt # 그래프를 그리는 matplotlib의 시각화 도구 pyplot

def f(x):
    return 3*x**2 - 4*x + 5

# print(f(3.0))

# xs = np.arange(-5, 5, 0.25)
# ys = f(xs)

# plt.plot(xs, ys)
# plt.show()

"""
h = 0.00001
x = float(input())
a = (f(x+h)-f(x))/h
print(a)
"""

"""
a = 2.0
b = -3.0
c = 10.0
d = a*b + c
print(d)
"""
"""
h = 0.0001
a = 2.0
b = -3.0
c = 10.0
d1 = a*b + c
a += h
d2 = a*b + c

print('d1', d1)
print('d2', d2)
print('기울기', (d2-d1)/h)
"""

class Value:
    def __init__(self, data, _children=(), _op='', label=''): # 매개변수에 _backward를 받지 않는 이유는 리프 노드는 역전파가 필요 없으니까 init에서 일괄적으로 선언하지 않고 연산 메서드에서 _backward를 붙임
        # init의 매개변수는 init 메서드 내부에서만 유효하기 때문에 self.이름 = 값 형태로 객체에 저장한다. 그러면 다른 메서드 및 객체 밖에서도 사용할 수 있음
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None # lambda는 이름 없는 함수를 정의하는 예약어, 입력 없이 실행되어 None 값을 반환하는 이름 없는 함수
        self._prev = set(_children) # set 함수는 중복 제거용 python 내장 함수
        self._op = _op
        self.label = label

    def __repr__(self): # Representaion = 표현
        return f"Value(data={self.data})"

    def __add__(self, other): # + 기호를 만나면 무조건 __add__ 메서드가 호출, 매직 메서드(던더 메서드)
        other = other if isinstance(other, Value) else Value(other) # isinstance(확인할 대상, 자료형 또는 클래스), other이 Value일 경우 참 반환, 아닐 경우 Value(other) 선언 
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward # 함수 실행 시, 괄호를 붙이면 함수를 실행하고 그 결과를 대입하는 거지만, 괄호가 없으면 함수 그 자체를 대입하는 의미
        return out

    def __mul__(self, other): # * 기호를 만나면 __mul__ 메서드가 호출
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, other): # power = 거듭제곱
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self, ), f'**{other}')
        
        def _backward():
            self.grad += (other * self.data**(other-1)) * out.grad
        out._backward = _backward

        return out

    def __radd__(self, other):
        return self + other 
    
    def __rmul__(self, other): # 2 * a 연산을 한다고 가정하면 2는 int고 a는 Value라서 타입 에러가 난다, 고로 a * 2로 연산 순서를 바꿔 재호출함
        return self * other  # 파이썬은 연산 시 항상 좌측 피연산자의 매직 메서드를 호출한다

    def __truediv__(self, other): # True Divsion = 진정한 나눗셈(소수점까지 계산) __floordiv__라고 소수점 버리고 몫만 구하는 나눗셈도 있음  
        # a / b 를 다르게 표현하면 a * b**-1, a * b⁻¹ 가 된다  
        return self * other**-1 

    def __neg__(self):  # 덧셈을 뺄셈으로 전환, -1을 곱해줌
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def tanh(self):
        x = self.data
        t = (math.exp(2*x) - 1)/(math.exp(2*x) + 1) # math.exp = eˣ, exponential = 지수함수
        out = Value(t, (self, ), 'tanh')

        def _backward():
            self.grad += (1- t**2) * out.grad
        out._backward = _backward

        return out

    def exp(self):
        x = self.data
        out = Value(math.exp(x), (self, ), 'exp') # (self)로 넘기면 일반 괄호로 인식 (self, )로 넘겨줘야 원소가 하나인 튜플로 인식함, 튜플은 수정이 불가능한 리스트

        def _backward():
            self.grad += out.data * out.grad # 자연상수 e의 거듭제곱은 미분해도 결과가 같다.
        out._backward = _backward

        return out

    def backward(self):
        topo = []
        visited = set()
        def build_topo(v): # topo = Topological order(위상 순서)
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v) # list는 append를 사용해 요소를 추가하고, 집합은 add를 사용해 추가
        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

"""
a = Value(2.0, label='a')
b = Value(-3.0, label='b')
c = Value(10.0, label='c')
e = a * b; e.label = 'e'
d = e + c; d.label = 'd'
f = Value(-2.0, label='f')
L = d * f; L.label = 'L'

print(a + b)
print(a*b)
"""

# 각 메서드는 언제 호출되는지, 따로 정의한 적이 없는데 add 메서드를 사용하면 각 덧셈이 어떻게 구현이 되는지, self 인자는 뭔지 궁금한 것도 많고 답을 들어도 잘 와닿지는 않지만, 익숙해지는 중이다.
# 처음엔 _children이 이해가 잘 가지 않았는데 노력해보니 알 것도 같다. add 혹은 mul 메서드에서 out을 반환하면 out이 그대로 객체로 선언되면서 Value 클래스 통해 선언이 되는 듯 싶다. 
# 그럼 self, other가 _childern 튜플에 저장이 되고 set 함수를 통해 중복이 제거되어 prev 변수에 저장이 되는 구조인가.
# 재귀적인 그래프인 거였구나. 이제 좀 알 것 같다.
"""
print(d._prev)
print(d._op)
"""

from graphviz import Digraph

def trace(root):
    # builds a set of all nodes and edges in a graph
    nodes, edges = set(), set()
    def build(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child)
    # 위에서 build 함수를 정의하고 밑에서 build 함수를 실행
    # nodes에 v가 없다면, v를 추가하고 edges에도 child, v쌍을 추가. 이후 build를 또 호출해서 재귀적으로 동작
    build(root)
    return nodes, edges

# d 라는 객체에는 d.data : 4.0 실제 계산된 결과, d._prev : {Value(data=-6.0), Value(data=10.0)}
# d를 만들어낸 앞 단계 부모 객체들, d._op : '+' 자신을 만들어낸 연산 기호
# 이렇게 3개의 값이 있고, trace(d)를 하게 되면 우선 노드와 엣지라는 중복 없는 집합 변수를 만들고,
# 밑에 build(root)라는 코드를 만나면 nodes 변수에 v 인스턴스 값이 들어가고


def draw_dot(root):
    # 확장자는 svg(이미지 파일 형식 중 하나인데 픽셀이 아니라 점 선 도형을 좌표로 정의함)
    # attr은 attribute의 줄임말, 속성 혹은 특성. 왼쪽에서 오른쪽으로 화살표가 뻗어나감.
    # 위에서 edges.add(child, v) 보면 child가 왼쪽, v가 오른쪽
    dot = Digraph(format='svg', graph_attr={'rankdir': 'LR'}) # LR = left to right

    # 위 trace 함수에 있는 nodes, edges와 여기에서 정의된 nodes, edges는 서로 다른 지역 변수에 존재하기 때문에 충돌나지 않음.
    nodes, edges = trace(root)

    for n in nodes:
        # nodes 안에 있는 값을 하나씩 빼온 뒤 id를 부여
        uid = str(id(n))
        # for any value in the graph, create a retangular ('record') node for it
        dot.node(name = uid, label = "{ %s | data%.4f | grad%.4f}" % (n.label, n.data, n.grad), shape='record')
        # 위에 부여한 id를 상자에 넣고(name), 상자 안에 .data를 넣고(label), 노드 모양은 record, 각진 박스 모양으로 그림(shape)
        if n._op:
            # 객체 중 ._op는 이 코드를 적용
            # 기존 uid 뒤에 기호를 추가로 붙이고 라벨은 ._op 기호 그대로
            # if this value is a result of some operation, create an op node for it
            dot.node(name = uid + n._op, label = n._op)
            # and connect this node to it
            dot.edge(uid + n._op, uid)
            # 노드는  데이터가 담기는 점, 동그라미, 네모 박스
            # 엣지는 노드와 노드 사이의 관계를 나타내는 연결선, 화살표

    for n1, n2 in edges:
        # connect n1 to the op node of n2
        dot.edge(str(id(n1)), str(id(n2)) + n2._op)
        # trace 함수에서 모아둔 child, v 쌍을 하나씩 꺼내고
        # child(네모) -> v(연산 기호) 화살표 연결 

    return dot

# 사실, 처음에는 a = Value(2.0) 이라고 선언하면 왜 a.data에 2.0라는 값이 들어가는지조차 이해하지 못했다.
# Value라는 클래스의 초기화 함수의 매개변수는 self, data, _children=(), _op='' 이렇게 4개인데 왜 굳이 data라는 변수에 2.0라는 값을
# 넣으라고 명시한 적이 없는데. 
# 계속해서 파고든 결과 이유를 알 수 있었는데, python이 개발 편의를 위해 암묵적으로 순서에 맞게 매핑한다고 한다.
# a = Value(2.0) 이면 가장 첫번째 매개변수인 self에는 a가 들어가고 이후 data에 유저가 입력한 2.0이 들어가고.
# 그리고 내부의 self.data = data 코드를 통해 최종적으로 a.data에 2.0이 저장되는 구조임을 알았다.

# draw_dot(d).render('graph', view=True)
# draw_dot(L).render('graph', view=True)

# 미분은 험수의 입력값이 h만큼 변할 때, 출력값이 얼마나 변하는가를 구하는 연산.
# 자기 자신에 대해 미분을 하면 결과, 즉 기울기는 1이다.
# ((L+h) - L) / H = 1

def lol():

    h = 0.001

    a = Value(2.0, label='a')
    b = Value(-3.0, label='b')
    c = Value(10.0, label='c')
    e = a * b; e.label = 'e'
    d = e + c; d.label = 'd'
    f = Value(-2.0, label='f')
    L = d * f; L.label = 'L'
    L1 = L.data

    a = Value(2.0, label='a')
    b = Value(-3.0, label='b')
    c = Value(10.0, label='c')
    e = a * b; e.label = 'e'
    d = e + c; d.label = 'd'
    f = Value(-2.0, label='f')
    L = d * f; L.label = 'L'
    L2 = L.data

    print((L2-L1)/h)

# lol()

# 국소 미분이란 한 연산에서, 그 연산의 입력이 아주 조금 변할 때, 그 연산의 출력이 얼마나 변하는지를 나타낸 미분값, 한 연산으로 범위가 한정됨
# A가 변할 때, B가 몇 배로 변하는가, B가 변할 때 C가 몇 배로 변하는가를 알면 (A의 국소미분 × B 기울기) 계산을 통해 A가 변할 때 C가 몇 배로 변하는가를 구할 수 있다.
# 그게 지금 배우는 역전파 과정. 우측 노드의 기울기와 좌측 노드의 국소 미분을 곱해서 좌측 노드의 기울기를 구할 수 있다. 이 과정을 통해 L를 줄이기 위해 각 노드의 값을 얼마나 수정해야 하는지 알아낼 수 있고.
# 이게 미분 연쇄 법칙인거구나. 
# 덧셈 노드의 미분값은 1이기 때문에 우측 노드 기울기를 그대로 가져옴. 그래서 기울기 분배기라고도 불린다.

# 멀티 레이어 퍼셉트론
# 여러 층을 가진 인공 신경망
# y = wx+b 같은 선형 회귀 함수가 여러 층을 이루는 형태. 선형 함수를 지난 후 활성화 함수를 통과시킨 뒤 다음 층으로 향한다.

# plt.plot 첫 번째 자리는 x 좌표. np.arange(-5, 5, 0.2) 마이너스 5부터 5까지 0.2 간격으로 배열 생성. 
# 두 번째 자리는 y 좌표. np.tanh함수를 통과시킴.  tanh는 하이퍼볼릭 탄젠트 함수. 편의상 원점 대칭 시그모이드 함수라고 생각하면 편함. 범위는 -1~1
# plt.figure(); plt.plot(np.arange(-5, 5, 0.2), np.tanh(np.arange(-5, 5, 0.2))); plt.grid(); plt.show()

# inputs x1, x2
x1 = Value(2.0, label='x1')
x2 = Value(0.0, label='x2')

# weights w1, w2
w1 = Value(-3.0, label='w1')
w2 = Value(1.0, label='w2')

# bias of the neuron
b = Value(6.8813735870195432, label='b')
x1w1 = x1*w1; x1w1.label='x1w1'
x2w2 = x2*w2; x2w2.label='x2w2'
x1w1x2w2 = x1w1 + x2w2; x1w1x2w2.label = 'x1w1 + x2w2'
n = x1w1x2w2 + b; n.label = 'n'
o = n.tanh(); o.label = 'o'
o.grad = 1.0
# o._backward()
# n._backward()
e = (2*n).exp()
o = (e - 1) / (e + 1)
o.label = 'o'

# 활성화 함수가 없으면 선형 회귀 함수가 계속 층을 거쳐봤자 결국 연산만 복잡한 선형 회귀 함수가 된다.
# 뉴런처럼 신호가 특정 임계치를 넘어야 발화하도록 해주는 역할이다.
# 선형회귀를 쓰는 이유. 행렬 연산이 가능하기 때문. 행렬 연산은 매우 빠르다.
# 미분 가능하기 때문. 덕분에 역전파로 손쉽게 가중치를 업데이트 할 수 있다. 

# tanh(하이퍼볼릭 탄젠트) 함수 따로 공부해야겠다. 수식이 이해가 안가네.
# tanh의 도함수는 1 - tanh(x)²
# 미분 가능하다는 것 -> 기울기를 알 수 있다 
# -> 어느 방향으로 얼마나 수정해야 손실을 줄일지 알 수 있다
# -> 손실을 줄인다 -> 파라미터를 최적화하며 학습한다

# DAG(Directed Acyclic Graph, 방향성 비순환 그래프)
# 방향이 있는 간선으로 노드들을 연결하되, 순환이 없는 그래프 구조
# 쉽게 말해 시작점에서 끝으로 향하는 일방통행 길
# 신경망이 DAG 구조가 아니면 역전파 과정이 무한 루프에 빠진다.

o.backward()
# draw_dot(o).render('graph',view=True)

# list는 순서가 있고 중복 허용이 가능하고, set은 순서가 없고 중복 허용이 불가하다.

# a = Value(-2, label = 'a')
# b = Value(3, label = 'b')
# d = a + b; d.label = 'd'
# e = a * b; e.label = 'e'
# f = d * e; f.label = 'f'
# f.backward()
# draw_dot(f).render('graph', view=True)

# a = Value(2.0)
# b = Value(4.0)
# print(a / b) 

import torch

# micrograd는 스칼라이기 때문에, 단일 숫자를 입력하면 됐지만, pytorch는 텐서를 사용하기 때문에 배열 형태로 써야 한다
# double() 함수는 데이터 타입을 64비트 부동소수점으로 바꾸는 함수이다 pytorch는 기본적으로 메모리 효율을 위해 32비트를 사용
# item() 함수는 pytorch, Numpy 배열 전용 메서드로 원소가 하나인 텐서나 Numpy 배열을 int, float으로 꺼낼 때 사용
# requires_grad = True 를 하는 이유는 성능을 위해 기본적으로 일반 텐서의 기울기를 계산하지 않기 때문.
x1 = torch.Tensor([2.0]).double(); x1.requires_grad = True
x2 = torch.Tensor([0.0]).double(); x2.requires_grad = True
w1 = torch.Tensor([-3.0]).double(); w1.requires_grad = True
w2 = torch.Tensor([1.0]).double(); w2.requires_grad = True
b = torch.Tensor([6.8813735870195432]).double(); b.requires_grad = True
n = x1*w1 + x2*w2 + b
o = torch.tanh(n)

print(o.data.item())
o.backward()

# print('----')
# print('x2', x2.grad)
# print('w2', w2.grad)
# print('x1', x1.grad)
# print('w1', w1.grad)

import random

class Neuron:
    
    def __init__(self, nin): # nin = number of inputs의 약자 입력값의 갯수
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):
        # w × x + b
        # act = sum(wi*xi for wi, xi in zip(self.w, x)) + self.b # for문 표현식은 제너레이터 표현식 기능 차이는 없고 한 줄로 간결하게 표현하기 위함
        act = sum((wi*xi for wi, xi in zip(self.w, x)), self.b) # 내적 후 self.b를 더하는 게 아니라 초기값을 self.b로 하기
        # zip() 함수는 여러 개의 이터러블(리스트, 튜플 등)을 받아서 같은 위치에 있는 원소끼리 짝지어 튜플로 묶어주는 내장 함수이다.
        # w 텐서와 x 텐서의 같은 위치에 있는 원소끼리 xi, wi 로 뽑아서 곱해준 다음 다 더하고 마지막으로 편향까지 더해주는 식
        out = act.tanh()
        return out

    def parameters(self):
        return self.w + [self.b] 

class Layer:

    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)] # 리스트 컴프리헨션 문법으로 형태는 [표현식 for 변수 in 이터러블] 이렇다.

    def __call__(self, x): # __call__ 던더 메서드는 함수처럼 호출 가능, 객체(인자) = 객체.__call__(인자)
        outs = [n(x) for n in self.neurons] 
        return outs[0] if len(outs) == 1 else outs # 삼항 연산자 : 3개의 항을 취해 조건에 따라 두 개의 값 중 하나를 선택하는 연산자
        # 참일 때 값 if 조건식 else 거짓일 때 값

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]
        # params = []
        # for neuron in self. neurons:
        #     ps = neuron.parameters()
        #     params.extend(ps)
        # return params

class MLP:  # Multi-Layer Perceptron 여러 개의 층을 쌓아 만든 신경망

    def __init__(self, nin, nouts):
        sz = [nin] + nouts  # sz는 size의 약자, nouts는 number of outputs의 약자
        self.layers = [Layer(sz[i], sz[i + 1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
    
# init과 call
# 클래스 정의 직후: 클래스(설계도)만 존재하며, 인스턴스 객체는 아직 생성되지 않는다.
# 클래스 호출: MLP(...)처럼 클래스를 호출하면 인스턴스 객체가 생성되고, __init__ 메서드가 실행되어 객체의 속성을 초기화한다.
# 객체 호출: 생성된 객체를 n(x)처럼 함수 형태로 호출하면 __call__ 메서드가 실행된다.
# __new__ 라는 던더 메서드의 존재 여부도 알아두자

x = [2.0, 3.0, -1.0]
n = MLP(3, [4, 4, 1])
print(n(x))
print(len(n.parameters()))
# draw_dot(n(x)).render('graph',view = True)

# x의 복수형 xs, y의 복수형 ys
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
]
ys = [1.0, -1.0, -1.0, 1.0] # desired 

# draw_dot(loss).render("graph", view = True)
# n.layers[0].neurons[0].w[0].grad

for k in range(20):
    # 순전파 Forward pass
    ypred = [n(x) for x in xs] # ypred는 모델의 예측값
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))

    # 역전파 backpropagation
    for p in n.parameters():
        p.grad = 0.0
    loss.backward()


    # 업데이트 update
    for p in n.parameters():
        p.data += -0.05 * p.grad

    print(k, loss.data)
