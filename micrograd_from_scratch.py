import math
import numpy as np 
import matplotlib.pyplot as plt # 그래프를 그리는 matplotlib의 시각화 도구 pyplot

def f(x):
    return 3*x**2 - 4*x + 5

# print(f(3.0))

xs = np.arange(-5, 5, 0.25)
ys = f(xs)

plt.plot(xs, ys)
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
    def __init__(self, data, _children=(), _op=''):
        self.data = data
        # set 함수는 중복 제거용 python 내장 함수
        self._prev = set(_children)
        self._op = _op

    def __repr__(self):
        return f"Value(data={self.data})"

    def __add__(self, other):
        out = Value(self.data + other.data, (self, other), '+')
        return out

    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other), '*')
        return out

a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)
d = a*b + c

print(a + b)
print(a*b)

# 각 메서드는 언제 호출되는지, 따로 정의한 적이 없는데 add 메서드를 사용하면 각 덧셈이 어떻게 구현이 되는지, self 인자는 뭔지 궁금한 것도 많고 답을 들어도 잘 와닿지는 않지만, 익숙해지는 중이다.
# 처음엔 _children이 이해가 잘 가지 않았는데 노력해보니 알 것도 같다. add 혹은 mul 메서드에서 out을 반환하면 out이 그대로 객체로 선언되면서 Value 클래스 통해 선언이 되는 듯 싶다. 
# 그럼 self, other가 _childern 튜플에 저장이 되고 set 함수를 통해 중복이 제거되어 prev 변수에 저장이 되는 구조인가.
# 재귀적인 그래프인 거였구나. 이제 좀 알 것 같다.

print(d._prev)
print(d._op)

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
        dot.node(name = uid, label = "{ data%.4f }" % (n.data, ), shape='record')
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

draw_dot(d).render('graph', view=True)