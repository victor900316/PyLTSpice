
from pathlib import Path
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from MOS_enviroment import MOSFET128Env


# ======================================
# 1. 設定模型儲存位置
# ======================================

folder = Path(__file__).resolve().parent
model_folder = folder / "models"

model_folder.mkdir(exist_ok=True)

model_path = (
    model_folder / "MOS_PPO128_seed2026_20000"
)


# ======================================
# 2. 建立新版 MOSFET 環境
# ======================================

test_env = MOSFET128Env()

assert test_env.max_steps == 20, (
    "請先把 MOSFET128Env.max_steps 改成 20"
)

train_env = Monitor(test_env)


# ======================================
# 3. 建立 PPO 模型
# ======================================

model = PPO(
    "MlpPolicy",
    train_env,
    verbose=0,
    seed=2026,
    learning_rate=0.0003,
    n_steps=128,
    batch_size=64,
    gamma=0.99,
    ent_coef=0.02,
    device="cpu"
)


# ======================================
# 4. 開始訓練
# ======================================

print("===== MOSFET128 PPO 訓練 =====")

model.learn(total_timesteps=20000)

model.save(str(model_path))

print("PPO 訓練完成！")
print("實際訓練步數:", model.num_timesteps)
print("模型儲存位置:", model_path.with_suffix(".zip"))


# ======================================
# 5. 建立測試起點與最佳解基準
# ======================================

start_cases = []
feasible_powers = []

for w, l in test_env.all_designs:

    metrics = test_env.simulate(w, l)

    if test_env.is_success(metrics):
        feasible_powers.append(metrics["power_mw"])
    else:
        start_cases.append((w, l))

optimal_power = min(feasible_powers)

print("\n===== 測試準備 =====")
print("未達標起點數:", len(start_cases))
print("全域最低可行功耗:", round(optimal_power, 4), "mW")


# ======================================
# 6. PPO 測試
# ======================================

success_count = 0
optimal_count = 0

best_powers = []
first_success_steps = []

invalid_count = 0
action_counts = np.zeros(5, dtype=int)

print("\n===== PPO 測試 =====")

for w, l in start_cases:

    state, info = test_env.reset(
        options={
            "initial_w": w,
            "initial_l": l
        }
    )

    first_success_step = None

    for step in range(test_env.max_steps):

        action, _ = model.predict(
            state,
            deterministic=True
        )

        action = int(action)

        action_counts[action] += 1

        state, reward, terminated, truncated, info = (
            test_env.step(action)
        )

        if info["invalid_action"]:
            invalid_count += 1

        # 記錄第一次找到可行解的步數
        if info["success"] and first_success_step is None:
            first_success_step = info["steps"]

        if terminated or truncated:
            break

    # ==================================
    # 7. 統計每個 Episode 的最佳設計
    # ==================================

    if info["success"]:

        success_count += 1

        best_power = float(info["best_power_mw"])

        best_powers.append(best_power)
        first_success_steps.append(first_success_step)

        # 是否找到 Grid Search 的最佳功耗
        if np.isclose(
            best_power,
            optimal_power,
            atol=1e-5,
            rtol=0
        ):
            optimal_count += 1


# ======================================
# 8. 最終統計
# ======================================

total_cases = len(start_cases)

print("\n===== PPO128 最終測試結果 =====")

print("測試起點:", total_cases)
print("成功次數:", success_count)

print(
    "成功率:",
    f"{success_count / total_cases * 100:.1f}%"
)

print("找到全域最佳解次數:", optimal_count)

print(
    "全域最佳解命中率:",
    f"{optimal_count / total_cases * 100:.1f}%"
)

if best_powers:

    print(
        "成功回合平均最佳功耗:",
        round(float(np.mean(best_powers)), 4),
        "mW"
    )

    print(
        "成功時平均首次達標步數:",
        round(float(np.mean(first_success_steps)), 2)
    )

    avg_gap = (
        (np.mean(best_powers) - optimal_power)
        / optimal_power * 100
    )

    print(
        "平均功耗差距:",
        round(float(avg_gap), 2),
        "%"
    )

else:

    print("沒有任何成功回合，無法計算功耗平均值")

print("無效 Action 次數:", invalid_count)

print("\nAction 分布:")

for action in range(5):

    print(
        f"Action {action}: {action_counts[action]} 次"
    )

train_env.close()

print("\nMOSFET128 PPO 實驗完成！")
