
from pathlib import Path
from collections import Counter
import numpy as np
from stable_baselines3 import PPO
from RC_2parameter import RC2ParameterEnv

# 1. 載入模型
folder = Path(__file__).resolve().parent

model = PPO.load(
    str(folder / "models" / "RC_PPO_2parameter_shaping_5000.zip")
)

# 2. 建立固定的測試起點
# 從 RC 參數空間中抽出 30 組未達標的初始狀態
test_cases = []
for r in range(1000, 5001, 200):
    for c in range(5, 21):

        vout = 5 * (
            1 - np.exp(-0.020 / (r * c * 1e-6))
        )
        success = (
            abs(vout - 3.0) <= 0.1
            and c <= 8
        )

        if not success:
            test_cases.append((r, c))
rng_cases = np.random.default_rng(2026)

indices = rng_cases.choice(
    len(test_cases),
    size=30,
    replace=False
)

test_cases = [test_cases[int(i)] for i in indices]

# 3. 建立統一的測試函式
def evaluate(agent_name, repeats=1):

    env = RC2ParameterEnv()

    rng = np.random.default_rng(42)

    success_count = 0
    successful_steps = []
    action_count = Counter()
    initial_success_count = 0

    total_episodes = 0
    for r, c in test_cases:

        for _ in range(repeats):

            state, info = env.reset(
                options={
                    "initial_resistor": r,
                    "initial_capacitance_uf": c
                }
            )

            success = bool(info["initial_success"])

            if success:
                initial_success_count += 1

            while not success:

                # PPO 自己決策
                if agent_name == "PPO":
                    action, _ = model.predict(
                        state,
                        deterministic=True
                    )
                    action = int(action)

                # Random Agent 隨機決策
                else:
                    action = int(rng.integers(0, 5))

                action_count[action] += 1

                state, reward, terminated, truncated, info = (
                    env.step(action)
                )

                success = bool(info["success"])

                if terminated or truncated:
                    break

            total_episodes += 1

            if success:
                success_count += 1
                successful_steps.append(env.steps)

# 4. 統計結果
    success_rate = success_count / total_episodes * 100

    avg_steps = (
            np.mean(successful_steps)
            if successful_steps else None
        )

    print("\n========================")
    print("Agent:", agent_name)
    print("測試回合數:", total_episodes)
    print("初始已成功回合:", initial_success_count)
    print("成功次數:", success_count)
    print(f"成功率: {success_rate:.1f}%")

    if avg_steps is not None:
        print(f"成功時平均步數: {avg_steps:.2f}")
    else:
        print("成功時平均步數: N/A")

        print("Action 分布:")
    for action in range(5):
        print(
            f"Action {action}: "
            f"{action_count[action]} 次"
        )

    env.close()
# 5. 開始比較
print("固定測試初始狀態：", len(test_cases), "組")

evaluate("PPO", repeats=1)
evaluate("Random", repeats=5)

print("\n比較實驗完成！")

# ========================================
# 第25課 Part 2：Grid Search Baseline
# ========================================

print("\n===== Grid Search Baseline =====")

# 1. 建立所有 R、C 組合
grid_states = []

for r in range(1000, 5001, 200):
    for c in range(5, 21):
        grid_states.append((r, c))


# 2. 使用理論公式尋找符合規格的組合
def theoretical_vout(r, c):

    return 5 * (
        1 - np.exp(-0.020 / (r * c * 1e-6))
    )


success_states = []

for r, c in grid_states:

    voltage = theoretical_vout(r, c)

    if abs(voltage - 3.0) <= 0.1 and c <= 8:
        success_states.append((r, c))


print("搜尋組合數:", len(grid_states))
print("符合規格的組合數:", len(success_states))


# 3. 建立傳統搜尋環境
env = RC2ParameterEnv()

success_count = 0
successful_steps = []


# 4. 使用相同的30組初始條件
for initial_r, initial_c in test_cases:

    state, info = env.reset(
        options={
            "initial_resistor": initial_r,
            "initial_capacitance_uf": initial_c
        }
    )

    # 尋找需要最少調整次數的目標組合
    target_r, target_c = min(
        success_states,
        key=lambda goal:
            abs(initial_r - goal[0]) // 200
            + abs(initial_c - goal[1])
    )

    success = bool(info["initial_success"])

    # 5. 按照目標調整 R、C
    while not success and env.steps < env.max_steps:

        if env.resistor < target_r:
            action = 1

        elif env.resistor > target_r:
            action = 0

        elif env.capacitance_uf < target_c:
            action = 3

        elif env.capacitance_uf > target_c:
            action = 2

        else:
            break

        state, reward, terminated, truncated, info = (
            env.step(action)
        )

        success = bool(info["success"])

        if terminated or truncated:
            break

    if success:
        success_count += 1
        successful_steps.append(env.steps)


# 6. 統計結果
success_rate = success_count / len(test_cases) * 100

print("------------------------")
print("測試組數:", len(test_cases))
print("成功次數:", success_count)
print(f"成功率: {success_rate:.1f}%")

if successful_steps:
    print(
        "成功時平均步數:",
        round(np.mean(successful_steps), 2)
    )
else:
    print("成功時平均步數: N/A")

env.close()