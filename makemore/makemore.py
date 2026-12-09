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

for k,v in a:
    print(k, v)