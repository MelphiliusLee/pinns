import deepxde as dde
import numpy as np

geometry = dde.geometry.TimeDomain(0, 10)

def ode_system(x, y):
    y1, y2 = y[:, 0:1], y[:, 1:]
    dy1_x = dde.grad.jacobian(y, x, i=0)
    dy2_x = dde.grad.jacobian(y, x, i=1)
    return [dy1_x - y2, dy2_x + y1]

def boundary(x, on_initial) -> bool:
    return dde.utils.isclose(x[0], 0) 

def initial_condition() -> list[dde.icbc.IC]:
    ic1 = dde.icbc.IC(geometry, lambda x: 0, boundary, component=0)
    ic2 = dde.icbc.IC(geometry, lambda x: 1, boundary, component=1)
    return [ic1, ic2]

def func(x):
    return np.hstack((np.sin(x), np.cos(x)))

def data():
    return dde.data.PDE(
        geometry, ode_system, initial_condition(), 
        35, 2, solution=func, num_test=100
    )
    
def net():
    layer_size = [1] + [50] * 3 + [2]
    activation = "tanh"
    initializer = "Glorot uniform"
    return dde.maps.FNN(layer_size, activation, initializer)
    
def model():
    model = dde.Model(data(), net())
    model.compile("adam", lr=0.001)
    return model

def train():
    mod = model()
    loss_history, train_state = mod.train(iterations=20000)
    dde.saveplot(loss_history, train_state, issave=True, isplot=True)

def main():
    train()
    
if __name__ == "__main__":
    main()