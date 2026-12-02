
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from RC_2parameter import RC2ParameterEnv


# 1. 設定資料夾
folder = Path(__file__).resolve().parent

model_folder = folder / "models"
model_folder.mkdir(exist_ok=True)


# 2. 建立雙參數環境
env = RC2ParameterEnv()

# Monitor 用來記錄每個 Episode 的結果
env = Monitor(env)


# 3. 建立 PPO 模型
model = PPO(
    policy="MlpPolicy",
    env=env,
    verbose=1,
    seed=42,
    n_steps=64,
    batch_size=32,
    learning_rate=0.0003,
    gamma=0.99,
    ent_coef=0.02
)



# 4. 開始訓練
print("開始訓練雙參數 PPO!")

model.learn(total_timesteps=5000)


# 5. 儲存模型
save_path = model_folder / "RC_PPO_2parameter_entropy_5000"
model.save(str(save_path))

print("PPO 訓練完成！")
print("模型儲存位置:", save_path)


# 6. 關閉環境
env.close()
