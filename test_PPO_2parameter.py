
from pathlib import Path
from collections import Counter
from stable_baselines3 import PPO
from RC_2parameter import RC2ParameterEnv

# 1. 載入模型
folder = Path(__file__).resolve().parent

env = RC2ParameterEnv()

model = PPO.load(
    str(folder / "models" / "RC_PPO_2parameter_entropy_5000.zip")
)

# 2. 五組測試條件
test_cases = [
    (2000, 10),
    (3000, 8),
    (4000, 6),
    (1600, 15),
    (2400, 12)
]

success_count = 0
action_counter = Counter()

# 3. 開始測試
for r, c in test_cases:

    state, info = env.reset(
        options={
            "initial_resistor": r,
            "initial_capacitance_uf": c
        }
    )

    print("======================")
    print(f"初始 R={r}Ω, C={c}µF")

    success = info["initial_success"]

    while not success:

        action, _ = model.predict(
            state,
            deterministic=True
        )

        action = int(action)
        action_counter[action] += 1

        state, reward, terminated, truncated, info = env.step(action)

        success = info["success"]

        print(
            f"Step {env.steps}: "
            f"Action={action}, "
            f"R={info['resistor']}, "
            f"C={info['capacitance_uf']}, "
            f"Vout={info['vout']:.3f}, "
            f"Reward={reward:.3f}"
        )

        if terminated or truncated:
            break

    if success:
        success_count += 1

    print("結果:", "成功" if success else "失敗")
    print("總步數:", env.steps)

# 4. 統計結果
print("\n========== 測試總結 ==========")
print(f"成功率: {success_count}/{len(test_cases)} "
      f"({success_count / len(test_cases) * 100:.1f}%)")

print("Action 分布:")
for action in range(5):
    print(f"Action {action}: {action_counter[action]} 次")

import torch

print("\n===== PPO Action 機率分析 =====")

test_states = [
    (2000, 10),
    (3000, 8),
    (4000, 6),
    (1600, 15),
    (2400, 12)
]

for r, c in test_states:

    state, info = env.reset(
        options={
            "initial_resistor": r,
            "initial_capacitance_uf": c
        }
    )

    # 將 State 轉換成 PPO 可讀取的 Tensor
    obs_tensor, _ = model.policy.obs_to_tensor(state)

    # 取得模型對各個 Action 的機率分布
    with torch.no_grad():
        distribution = model.policy.get_distribution(obs_tensor)
        probabilities = distribution.distribution.probs

    probs = probabilities.cpu().numpy()[0]

    print("--------------------")
    print(f"R={r}Ω, C={c}µF")

    for action, probability in enumerate(probs):
        print(f"Action {action}: {probability:.3f}")

    print("最高機率 Action:", probs.argmax())


env.close()
