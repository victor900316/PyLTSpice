
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from PyLTSpice import SimRunner, SpiceEditor, LTspice, RawRead


class RC2ParameterEnv(gym.Env):

    def __init__(self):
        super().__init__()

        # 1. 電路目標
        self.target_voltage = 3.0
        self.target_time = 0.020
        self.max_steps = 20

        # 2. R、C 範圍
        self.min_r = 1000
        self.max_r = 5000
        self.min_c = 5
        self.max_c = 20

        # 3. Action Space
        self.action_space = spaces.Discrete(5)

        # 4. Observation Space
        # State = [R/5000, C/20, Vout/5]
        self.observation_space = spaces.Box(
            low=np.array([0.2, 0.25, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        # 5. 初始參數
        self.resistor = 2000
        self.capacitance_uf = 10
        self.steps = 0

        # 6. LTspice 設定
        folder = Path(__file__).resolve().parent
        self.circuit = folder / "RC_test.asc"

        # 填入之前成功執行的 LTspice.exe 路徑
        ltspice_path = r"D:\LTspice.exe"

        my_ltspice = LTspice.create_from(ltspice_path)

        self.runner = SimRunner(
            simulator=my_ltspice,
            output_folder=str(folder / "simulation_results")
        )

        # 7. 快取模擬結果
        self.cache = {}

    # 8. 執行 LTspice 模擬
    def calculate_vout(self):

        key = (self.resistor, self.capacitance_uf)

        if key in self.cache:
            return self.cache[key]

        netlist = SpiceEditor(str(self.circuit))

        netlist.set_component_value(
            "R1", str(self.resistor)
        )

        netlist.set_component_value(
            "C1", f"{self.capacitance_uf}u"
        )

        raw_file, log_file = self.runner.run_now(
            netlist,
            run_filename=(
                f"RC_R{self.resistor}_C"
                f"{self.capacitance_uf}u.net"
            )
        )

        if raw_file is None:
            raise RuntimeError("LTspice 模擬失敗")

        raw = RawRead(str(raw_file), traces_to_read=["time", "V(Vout)"])

        time = raw.get_axis()
        vout = raw.get_trace("V(Vout)").get_wave()

        voltage = float(
            np.interp(self.target_time, time, vout)
        )

        self.cache[key] = voltage

        return voltage

    # 9. 取得 State
    def get_state(self):

        voltage = self.calculate_vout()

        state = np.array([
            self.resistor / self.max_r,
            self.capacitance_uf / self.max_c,
            voltage / 5.0
        ], dtype=np.float32)

        return state

    # 10. 重設環境
    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)

        options = options or {}

        # 情況 1：測試時指定 R、C
        if "initial_resistor" in options and "initial_capacitance_uf" in options:

            self.resistor = int(options["initial_resistor"])
            self.capacitance_uf = int(options["initial_capacitance_uf"])

            if not (
                self.min_r <= self.resistor <= self.max_r
                and (self.resistor - self.min_r) % 200 == 0
                and self.min_c <= self.capacitance_uf <= self.max_c
            ):
                raise ValueError("指定的 R、C 超出允許範圍或步距")

        # 情況 2：訓練時隨機產生初始狀態
        else:

            while True:
                self.resistor = int(
                    self.np_random.integers(5, 26) * 200
                )

                self.capacitance_uf = int(
                    self.np_random.integers(5, 21)
                )

                voltage = self.calculate_vout()

                # 避免抽到已經成功的狀態
                success = (
                    abs(voltage - self.target_voltage) <= 0.1
                    and self.capacitance_uf <= 8
                )

                if not success:
                    break

        self.steps = 0

        state = self.get_state()

        assert self.observation_space.contains(state), \
            "State 超出 Observation Space 範圍"

        initial_error = abs(
            self.calculate_vout() - self.target_voltage
        )

        initial_success = (
            initial_error <= 0.1
            and self.capacitance_uf <= 8
        )

        info = {
            "initial_success": bool(initial_success),
            "resistor": self.resistor,
            "capacitance_uf": self.capacitance_uf
        }

        return state, info

    # 11. 執行 Action
    def step(self, action):

        action = int(action)
        self.steps += 1

        # 記錄修改前的電路品質
        old_vout = self.calculate_vout()

        old_error = abs(old_vout - self.target_voltage)

        old_capacitor_penalty = 0.1 * max(
            0, self.capacitance_uf - 8
        )

        phi_before = -(old_error + old_capacitor_penalty)


        if action == 0:
            self.resistor -= 200

        elif action == 1:
            self.resistor += 200

        elif action == 2:
            self.capacitance_uf -= 1

        elif action == 3:
            self.capacitance_uf += 1

        elif action == 4:
            pass

        else:
            raise ValueError("無效的 Action")

        self.resistor = int(np.clip(
            self.resistor,
            self.min_r,
            self.max_r
        ))

        self.capacitance_uf = int(np.clip(
            self.capacitance_uf,
            self.min_c,
            self.max_c
        ))

        # 執行模擬
        vout = self.calculate_vout()

        # 第16課先使用最簡單的 Reward
        
    
        # 1. 計算修改後的電壓誤差
        error = abs(vout - self.target_voltage)

        # 2. 電容超出規格的懲罰
        capacitor_penalty = 0.1 * max(
            0, self.capacitance_uf - 8
        )

        # 3. 成功判斷
        voltage_ok = error <= 0.1
        capacitor_ok = self.capacitance_uf <= 8

        success = voltage_ok and capacitor_ok

        # 4. 原本的 Reward
        bonus = 5.0 if success else 0.0

        original_reward = -error - capacitor_penalty + bonus

        # 5. 結束條件
        terminated = bool(success)
        truncated = bool(
            self.steps >= self.max_steps and not terminated
        )

        # 6. Reward Shaping
        gamma = 0.99

        phi_after = -(error + capacitor_penalty)

        # 成功終止時，終止狀態的 Potential 設為 0
        if terminated:
            phi_after = 0.0

        shaping_reward = gamma * phi_after - phi_before

        # 7. 最終 Reward
        reward = original_reward + shaping_reward

        state = self.get_state()

        info = {
            "resistor": self.resistor,
            "capacitance_uf": self.capacitance_uf,
            "vout": vout,
            "error": error,
            "capacitor_penalty": capacitor_penalty,
            "voltage_ok": voltage_ok,
            "capacitor_ok": capacitor_ok,
            "success": success,
            "original_reward": original_reward,
            "shaping_reward": shaping_reward,
            "phi_before": phi_before,
            "phi_after": phi_after
        }

        return state, reward, terminated, truncated, info


# 12. 手動測試
# if __name__ == "__main__":

#     env = RC2ParameterEnv()

#     state, info = env.reset()

#     print("初始 R1:", env.resistor)
#     print("初始 C1:", env.capacitance_uf)
#     print("初始 Vout:", round(env.calculate_vout(), 3))

#     actions = [2, 1, 1]

#     for action in actions:

#         state, reward, terminated, truncated, info = env.step(action)

#         print("----------------")
#         print("Action:", action)
#         print("R1:", info["resistor"])
#         print("C1:", info["capacitance_uf"])
#         print("Vout:", round(info["vout"], 3))
#         print("Reward:", round(reward, 3))
#         print("State:", state)

#         if terminated or truncated:
#             print("Episode 結束")
#             break

#     env.close()
    

if __name__ == "__main__":

    env = RC2ParameterEnv()

    gamma = 0.99

    # 兩條測試路徑
    test_paths = {
        "A_成功路徑": [2, 1],
        "B_持續減少電容": [2] * 20
    }

    for path_name, actions in test_paths.items():

        # 每條路徑都從相同條件出發
        state, info = env.reset(
            options={
                "initial_resistor": 2400,
                "initial_capacitance_uf": 9
            }
        )

        original_return = 0.0
        shaped_return = 0.0
        invalid_count = 0
        success = False

        print("\n========================")
        print("測試路徑:", path_name)

        for t, action in enumerate(actions):

            # 記錄動作之前的參數
            old_r = env.resistor
            old_c = env.capacitance_uf

            state, reward, terminated, truncated, info = (
                env.step(action)
            )

            # 檢查動作是否真正改變參數
            if (
                old_r == env.resistor
                and old_c == env.capacitance_uf
                and action != 4
            ):
                invalid_count += 1

            # 計算兩種累積折扣 Reward
            original_return += (
                gamma ** t * info["original_reward"]
            )

            shaped_return += (
                gamma ** t * reward
            )

            success = bool(info["success"])

            print(
                f"Step {t+1}: "
                f"Action={action}, "
                f"R={env.resistor}, "
                f"C={env.capacitance_uf}, "
                f"Vout={info['vout']:.3f}, "
                f"Reward={reward:.3f}"
            )

            if terminated or truncated:
                break

        print("\n----- 路徑總結 -----")
        print("成功:", success)
        print("總步數:", env.steps)
        print("無效 Action 次數:", invalid_count)
        print("Terminated:", terminated)
        print("Truncated:", truncated)
        print("最後 Phi:", round(info["phi_after"], 3))

        print(
            "Original 累積 Reward:",
            round(original_return, 3)
        )

        print(
            "Shaping 累積 Reward:",
            round(shaped_return, 3)
        )

    env.close()

