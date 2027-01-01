
from pathlib import Path
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from MOS_enviroment import MOSFETEnv


# =====================================
# 1. 設定模型路徑
# =====================================

folder = Path(__file__).resolve().parent
model_folder = folder / "models"
model_folder.mkdir(exist_ok=True)

original_model = model_folder / "MOS_PPO_5000.zip"

if not original_model.is_file():
    raise FileNotFoundError(original_model)


# =====================================
# 2. 使用不同 Seed 訓練 PPO
# =====================================

seeds = [123, 2026]

for seed in seeds:

    print(f"\n===== 訓練 Seed {seed} =====")

    # 每個 Seed 建立全新的環境與模型
    env = Monitor(MOSFETEnv())

    model = PPO(
        "MlpPolicy",
        env,
        verbose=0,
        seed=seed,
        learning_rate=0.0003,
        n_steps=64,
        batch_size=32,
        gamma=0.99,
        ent_coef=0.01,
        device="cpu"
    )

    model.learn(total_timesteps=5000)

    save_path = model_folder / f"MOS_PPO_seed{seed}_5000"

    model.save(str(save_path))

    print(f"Seed {seed} 訓練完成")
    print("模型已儲存:", save_path.with_suffix(".zip"))

    env.close()


# =====================================
# 3. 建立一致的測試起點
# =====================================

test_env = MOSFETEnv()

start_cases = []

for w, l in test_env.all_designs:

    metrics = test_env.simulate(w, l)

    if not test_env.is_success(metrics):
        start_cases.append((w, l))

print("\n測試初始組合數:", len(start_cases))


# =====================================
# 4. 定義 PPO 評估函式
# =====================================

def evaluate(model, name):

    success_count = 0
    successful_steps = []
    all_steps = []
    invalid_count = 0
    action_counts = np.zeros(4, dtype=int)

    for w, l in start_cases:

        state, info = test_env.reset(
            options={
                "initial_w": w,
                "initial_l": l
            }
        )

        while True:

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

            if terminated:
                success_count += 1
                successful_steps.append(info["steps"])

            if terminated or truncated:
                break

        all_steps.append(info["steps"])

    success_rate = (
        success_count / len(start_cases) * 100
    )

    avg_success_steps = (
        float(np.mean(successful_steps))
        if successful_steps else None
    )

    print(f"\n===== {name} 評估結果 =====")
    print("成功次數:", success_count)
    print(f"成功率: {success_rate:.1f}%")
    print("成功時平均步數:", avg_success_steps)
    print("所有回合平均步數:", round(np.mean(all_steps), 2))
    print("無效 Action 次數:", invalid_count)
    print("Action 分布:", action_counts.tolist())

    return {
        "name": name,
        "success_rate": success_rate,
        "avg_steps": float(np.mean(all_steps)),
        "invalid": invalid_count
    }


# =====================================
# 5. 評估三個模型
# =====================================

results = []

models = [
    ("Seed 42", original_model),
    ("Seed 123", model_folder / "MOS_PPO_seed123_5000.zip"),
    ("Seed 2026", model_folder / "MOS_PPO_seed2026_5000.zip")
]

for name, path in models:

    model = PPO.load(str(path))

    result = evaluate(model, name)

    results.append(result)


# =====================================
# 6. 統計所有 Seed 的結果
# =====================================

print("\n===== PPO 不同 Seed 比較 =====")

print("Seed | Success Rate | Avg Steps | Invalid")
print("----------------------------------------")

for result in results:

    print(
        f"{result['name']:9} | "
        f"{result['success_rate']:6.1f}% | "
        f"{result['avg_steps']:6.2f} | "
        f"{result['invalid']}"
    )

rates = [r["success_rate"] for r in results]

print("\n平均成功率:", round(np.mean(rates), 2), "%")
print("成功率標準差:", round(np.std(rates), 2))

test_env.close()

