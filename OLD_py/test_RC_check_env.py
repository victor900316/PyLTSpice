
from RC_2parameter import RC2ParameterEnv
from stable_baselines3.common.env_checker import check_env

# 1. 建立環境
env = RC2ParameterEnv()

# 2. 執行環境驗證
check_env(env, skip_render_check=True)

# 3. 通過驗證後顯示訊息
print("Gymnasium 環境檢查成功！")

# 4. 關閉環境
env.close()
