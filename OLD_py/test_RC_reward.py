
from RC_2parameter import RC2ParameterEnv

env = RC2ParameterEnv()

# 指定不同的測試條件
test_cases = [
    (3000, 7),
    (2400, 9),
    (2000, 10),
    (2000, 5)
]

for r, c in test_cases:

    env.reset()

    env.resistor = r
    env.capacitance_uf = c
    env.steps = 0

    # Action 4：不改變 R、C
    state, reward, terminated, truncated, info = env.step(4)

    print("--------------------")
    print("R1:", r)
    print("C1:", c)
    print("Vout:", round(info["vout"], 3))
    print("Reward:", round(reward, 3))
    print("Voltage OK:", info["voltage_ok"])
    print("Capacitor OK:", info["capacitor_ok"])
    print("Success:", info["success"])

env.close()
