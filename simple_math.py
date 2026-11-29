def f(x):
    return x**2 + 2*x + 1

x = 5 
y = f(x)

print("Input:", x)
print("Output:", y)

#--------------------------------------------------
import numpy as np

# create vectors
a = np.array([1,2,3])
b = np.array([4,5,6])

# vectors addition
print(a+b)

# scalar multiplication
print(2*a)

# Dot product
print(np.dot(a,b))

#--------------------------------------------------
import numpy as np

a = np.array([1,2,3])
b = np.array([4,5,6])

# dot product 
print(np.dot(a, b))
# This works too.
a @ b

#--------------------------------------------------
import numpy as np
A = np.array([[1,2,3], [4,5,6]])

# tranpose
print(A.T)