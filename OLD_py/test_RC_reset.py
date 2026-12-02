
from RC_2parameter import RC2ParameterEnv

env = RC2ParameterEnv()

# 測試一：一般隨機初始化
print("===== 隨機初始化 =====")

for i in range(5):

    state, info = env.reset()

    print("--------------------")
    print("Episode:", i + 1)
    print("R1:", env.resistor)
    print("C1:", env.capacitance_uf)
    print("Vout:", round(env.calculate_vout(), 3))
    print("Initial Success:", info["initial_success"])
    print("State 合法:", env.observation_space.contains(state))


# 測試二：指定一組已經成功的參數
print("\n===== 指定成功狀態 =====")

state, info = env.reset(
    options={
        "initial_resistor": 3000,
        "initial_capacitance_uf": 7
    }
)

print("R1:", env.resistor)
print("C1:", env.capacitance_uf)
print("Vout:", round(env.calculate_vout(), 3))
print("Initial Success:", info["initial_success"])


# 測試三：指定未成功的參數
print("\n===== 指定未成功狀態 =====")

state, info = env.reset(
    options={
        "initial_resistor": 2000,
        "initial_capacitance_uf": 10
    }
)

print("R1:", env.resistor)
print("C1:", env.capacitance_uf)
print("Vout:", round(env.calculate_vout(), 3))
print("Initial Success:", info["initial_success"])

env.close()
