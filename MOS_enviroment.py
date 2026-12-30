
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3.common.env_checker import check_env

from PyLTSpice import (
    SpiceEditor,
    SimRunner,
    LTspice,
    RawRead
)


class MOSFETEnv(gym.Env):

    def __init__(self):
        super().__init__()

        # 1. 電路位置與 LTspice 設定
        folder = Path(__file__).resolve().parent
        circuit = folder / "MOS_CS.asc"

        ltspice_path = Path(r"D:\LTspice.exe")

        if not ltspice_path.is_file():
            raise FileNotFoundError(ltspice_path)

        if not circuit.is_file():
            raise FileNotFoundError(circuit)

        LTspice.create_from(ltspice_path)

        self.runner = SimRunner(
            output_folder=str(folder / "simulation_results"),
            simulator=LTspice
        )

        # AC 電路
        self.ac_editor = SpiceEditor(str(circuit))

        # DC 電路
        self.dc_editor = SpiceEditor(str(circuit))
        self.dc_editor.remove_Xinstruction(r"\.AC.*")
        self.dc_editor.add_instruction(".op")

        # 2. 設計參數空間
        self.W_values = [10, 20, 30, 40]
        self.L_values = [1, 2, 3]

        self.all_designs = [
            (w, l)
            for w in self.W_values
            for l in self.L_values
        ]

        # 3. 電路規格
        self.target_gain = 15.0  # dB
        self.max_power = 1.0     # mW

        self.VDD = 5.0
        self.RD = 10000.0

        self.max_steps = 10

        # 4. Action Space
        # 0: W-10, 1: W+10
        # 2: L-1,  3: L+1
        self.action_space = spaces.Discrete(4)

        # 5. Observation Space
        # [W/40, L/3, Gain特徵, Power特徵, Vout/5]
        self.observation_space = spaces.Box(
            low=np.array(
                [0.25, 1/3, -1, -1, 0],
                dtype=np.float32
            ),
            high=np.array(
                [1, 1, 1, 1, 1],
                dtype=np.float32
            ),
            dtype=np.float32
        )

        # 快取相同 W/L 的模擬結果
        self.cache = {}

        self.W = 20
        self.L = 2
        self.steps = 0
        self.metrics = None

    # ======================================
    # 6. 執行 LTspice 模擬
    # ======================================

    def simulate(self, W, L):

        key = (W, L)

        if key in self.cache:
            return self.cache[key]

        # 修改 AC 電路的 W/L
        self.ac_editor.set_component_parameters(
            "M1",
            w=f"{W}u",
            l=f"{L}u"
        )

        ac_file, ac_log = self.runner.run_now(
            self.ac_editor,
            run_filename=f"ENV_AC_W{W}_L{L}.net"
        )

        if ac_file is None or ac_log is None:
            raise RuntimeError("AC 模擬失敗")

        ac_raw = RawRead(
            str(Path(ac_log).with_suffix(".raw"))
        )

        frequency = np.asarray(
            ac_raw.get_trace("frequency").get_wave()
        ).real

        vin = np.asarray(
            ac_raw.get_trace("V(vin)").get_wave()
        )

        vout = np.asarray(
            ac_raw.get_trace("V(vout)").get_wave()
        )

        idx = int(np.argmin(abs(frequency - 1000)))

        if abs(vin[idx]) < 1e-12:
            raise ValueError("Vin AC 訊號為零")

        gain = vout[idx] / vin[idx]
        gain_db = float(
            20 * np.log10(abs(gain))
        )

        # 修改 DC 電路的 W/L
        self.dc_editor.set_component_parameters(
            "M1",
            w=f"{W}u",
            l=f"{L}u"
        )

        dc_file, dc_log = self.runner.run_now(
            self.dc_editor,
            run_filename=f"ENV_DC_W{W}_L{L}.net"
        )

        if dc_file is None:
            raise RuntimeError("DC 模擬失敗")

        dc_raw = RawRead(str(dc_file))

        vout_dc = float(np.real(
            dc_raw.get_trace("V(vout)").get_wave()[0]
        ))

        # 計算 Id 與電源功耗
        id_a = (self.VDD - vout_dc) / self.RD
        power_mw = self.VDD * id_a * 1000

        # 簡化模型的飽和區條件
        saturation = bool(vout_dc >= 0.5)

        result = {
            "gain_db": gain_db,
            "power_mw": float(power_mw),
            "vout_dc": vout_dc,
            "id_ma": float(id_a * 1000),
            "saturation": saturation
        }

        self.cache[key] = result

        return result

    # ======================================
    # 7. 檢查是否符合設計規格
    # ======================================

    def is_success(self, metrics):

        return bool(
            metrics["gain_db"] >= self.target_gain
            and metrics["power_mw"] <= self.max_power
            and metrics["saturation"]
        )

    # ======================================
    # 8. 產生 State
    # ======================================

    def get_state(self):

        m = self.metrics

        state = np.array([
            self.W / 40,
            self.L / 3,
            np.tanh(
                (m["gain_db"] - self.target_gain) / 10
            ),
            np.tanh(
                m["power_mw"] - self.max_power
            ),
            np.clip(m["vout_dc"] / 5, 0, 1)
        ], dtype=np.float32)

        return state

    # ======================================
    # 9. reset()
    # ======================================

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.steps = 0

        if options:
            # 可指定測試起點
            self.W = int(options["initial_w"])
            self.L = int(options["initial_l"])

            if (self.W, self.L) not in self.all_designs:
                raise ValueError("初始 W/L 超出範圍")

            self.metrics = self.simulate(
                self.W, self.L
            )

        else:
            # 隨機選擇尚未成功的電路起點
            order = self.np_random.permutation(
                len(self.all_designs)
            )

            for i in order:

                w, l = self.all_designs[int(i)]
                metrics = self.simulate(w, l)

                if not self.is_success(metrics):
                    self.W = w
                    self.L = l
                    self.metrics = metrics
                    break
            else:
                raise RuntimeError(
                    "所有初始設計都已符合規格"
                )

        state = self.get_state()

        info = {
            "W": self.W,
            "L": self.L,
            **self.metrics,
            "initial_success": self.is_success(
                self.metrics
            )
        }

        return state, info

    # ======================================
    # 10. step()
    # ======================================

    def step(self, action):

        action = int(action)

        if not self.action_space.contains(action):
            raise ValueError("無效的 Action 編號")

        old_W = self.W
        old_L = self.L

        w_idx = self.W_values.index(self.W)
        l_idx = self.L_values.index(self.L)

        if action == 0 and w_idx > 0:
            self.W = self.W_values[w_idx - 1]

        elif action == 1 and w_idx < 3:
            self.W = self.W_values[w_idx + 1]

        elif action == 2 and l_idx > 0:
            self.L = self.L_values[l_idx - 1]

        elif action == 3 and l_idx < 2:
            self.L = self.L_values[l_idx + 1]

        self.steps += 1

        invalid_action = (
            self.W == old_W and self.L == old_L
        )

        # 執行模擬，或使用快取
        self.metrics = self.simulate(
            self.W, self.L
        )

        # 計算規格違反程度
        gain_error = max(
            0.0,
            (self.target_gain
             - self.metrics["gain_db"]) / 15
        )

        power_error = max(
            0.0,
            self.metrics["power_mw"] - self.max_power
        )

        saturation_penalty = (
            0.0 if self.metrics["saturation"]
            else 1.0
        )

        reward = -(
            gain_error
            + power_error
            + saturation_penalty
        )

        # 上下限無效動作的額外懲罰
        if invalid_action:
            reward -= 0.25

        success = self.is_success(self.metrics)

        if success:
            reward += 5.0

        terminated = bool(success)

        truncated = bool(
            self.steps >= self.max_steps
            and not terminated
        )

        state = self.get_state()

        info = {
            "W": self.W,
            "L": self.L,
            **self.metrics,
            "success": success,
            "invalid_action": invalid_action,
            "steps": self.steps
        }

        return (
            state,
            float(reward),
            terminated,
            truncated,
            info
        )

# ======================================
# 第28課 Part 4：Gymnasium 環境驗證
# ======================================

# if __name__ == "__main__":

#     env = MOSFETEnv()

#     # 1. Stable-Baselines3 官方環境檢查
#     print("===== Gymnasium 環境驗證 =====")

#     check_env(
#         env,
#         warn=True,
#         skip_render_check=True
#     )

#     print("check_env() 通過！")

#     # ==================================
#     # 2. 隨機初始化測試
#     # ==================================

#     print("\n===== 隨機初始化測試 =====")

#     env.reset(seed=42)

#     for episode in range(5):

#         state, info = env.reset()

#         print(
#             f"Episode {episode + 1}: "
#             f"W={info['W']}um, "
#             f"L={info['L']}um, "
#             f"Gain={info['gain_db']:.3f}dB, "
#             f"Power={info['power_mw']:.4f}mW"
#         )

#         print(
#             "Initial Success:",
#             info["initial_success"]
#         )

#         print(
#             "State Valid:",
#             env.observation_space.contains(state)
#         )

#     # ==================================
#     # 3. 最大步數測試
#     # ==================================

#     print("\n===== 最大步數測試 =====")

#     # W 已經是最小值
#     state, info = env.reset(
#         options={
#             "initial_w": 10,
#             "initial_l": 2
#         }
#     )

#     # 持續執行無效 Action 0
#     for step in range(10):

#         state, reward, terminated, truncated, info = (
#             env.step(0)
#         )

#         print(
#             f"Step {step+1}: "
#             f"W={info['W']}, "
#             f"L={info['L']}, "
#             f"Reward={reward:.3f}, "
#             f"Terminated={terminated}, "
#             f"Truncated={truncated}"
#         )

#         if terminated or truncated:
#             break

#     print("\n===== 測試完成 =====")

#     env.close()


# ======================================
# 第29課 Part 1：Reward 路徑驗證
# ======================================

# if __name__ == "__main__":

#     env = MOSFETEnv()

#     gamma = 0.99

#     # 兩條路徑，起點完全相同
#     test_paths = {
#         "A_成功路徑": [1, 1],
#         "B_無效動作路徑": [0] * 10
#     }

#     for path_name, actions in test_paths.items():

#         # 重設到 W=10, L=2
#         state, info = env.reset(
#             options={
#                 "initial_w": 10,
#                 "initial_l": 2
#             }
#         )

#         total_reward = 0.0
#         invalid_count = 0

#         print("\n========================")
#         print("測試路徑:", path_name)

#         for t, action in enumerate(actions):

#             state, reward, terminated, truncated, info = (
#                 env.step(action)
#             )

#             # 折扣累積 Reward
#             total_reward += (gamma ** t) * reward

#             if info["invalid_action"]:
#                 invalid_count += 1

#             print(
#                 f"Step {t+1}: "
#                 f"Action={action}, "
#                 f"W={info['W']}, "
#                 f"L={info['L']}, "
#                 f"Gain={info['gain_db']:.3f}, "
#                 f"Power={info['power_mw']:.4f}, "
#                 f"Reward={reward:.3f}"
#             )

#             if terminated or truncated:
#                 break

#         print("\n----- 路徑總結 -----")
#         print("Success:", info["success"])
#         print("Steps:", info["steps"])
#         print("Invalid Actions:", invalid_count)
#         print("Terminated:", terminated)
#         print("Truncated:", truncated)
#         print(
#             "累積 Reward:",
#             round(total_reward, 3)
#         )

#     env.close()


# ======================================
# 第29課 Part 2：Random Agent Baseline
# ======================================

# if __name__ == "__main__":

#     env = MOSFETEnv()

#     # 固定隨機種子，方便重現結果
#     rng = np.random.default_rng(2026)sssssssss

#     # 每組未達標初始電路重複20次
#     repeats = 20

#     # 1. 找出所有尚未成功的初始電路
#     start_cases = []
#     for w, l in env.all_designs:

#         metrics = env.simulate(w, l)

#         if not env.is_success(metrics):
#             start_cases.append((w, l))

#     # 2. 統計變數
#     total_episodes = 0
#     success_count = 0
#     successful_steps = []
#     all_steps = []
#     invalid_count = 0

#     action_counts = np.zeros(4, dtype=int)

#     print("===== Random Agent Baseline =====")
#     print("未達標初始組合:", len(start_cases))

#     # 3. 每個起點重複測試
#     for w, l in start_cases:

#         case_success = 0

#         for episode in range(repeats):

#             state, info = env.reset(
#                 options={
#                     "initial_w": w,
#                     "initial_l": l
#                 }
#             )

#             total_episodes += 1

#             # 4. Random Agent 持續選擇 Action
#             for step in range(env.max_steps):

#                 action = int(rng.integers(0, 4))

#                 action_counts[action] += 1

#                 state, reward, terminated, truncated, info = (
#                     env.step(action)
#                 )

#                 if info["invalid_action"]:
#                     invalid_count += 1

#                 # 成功時停止回合
#                 if terminated:
#                     success_count += 1
#                     case_success += 1
#                     successful_steps.append(info["steps"])

#                 if terminated or truncated:
#                     break

#             all_steps.append(info["steps"])

#         print(
#             f"起點 W={w:2}um, L={l}: "
#             f"成功 {case_success}/{repeats} "
#             f"({case_success/repeats*100:.1f}%)"
#         )

#     # ======================================
#     # 5. 統計 Random Agent 結果
#     # ======================================

#     success_rate = (
#         success_count / total_episodes * 100
#     )

#     avg_success_steps = (
#         np.mean(successful_steps)
#         if successful_steps else None
#     )

#     print("\n===== Random Agent 測試結果 =====")

#     print("總測試回合:", total_episodes)
#     print("成功次數:", success_count)
#     print(f"成功率: {success_rate:.1f}%")

#     if avg_success_steps is not None:
#         print(
#             "成功時平均步數:",
#             round(avg_success_steps, 2)
#         )
#     else:
#         print("成功時平均步數: N/A")

#     print(
#         "所有回合平均步數:",
#         round(np.mean(all_steps), 2)
#     )

#     print("無效 Action 總數:", invalid_count)

#     print("\nAction 分布:")

#     for action in range(4):
#         print(
#             f"Action {action}: "
#             f"{action_counts[action]} 次"
#         )

#     env.close()

#     print("\nRandom Agent 測試完成！")


# ======================================
# 第29課 Part 4：Rule-Based Baseline
# ======================================

if __name__ == "__main__":

    env = MOSFETEnv()

    # 1. 找出所有符合規格的目標
    feasible_designs = []

    # 2. 找出所有未達標的起點
    start_cases = []

    for w, l in env.all_designs:

        metrics = env.simulate(w, l)

        if env.is_success(metrics):
            feasible_designs.append((w, l))
        else:
            start_cases.append((w, l))

    print("===== Rule-Based Agent 測試 =====")
    print("未達標初始組合:", len(start_cases))
    print("符合規格的組合:", feasible_designs)

    success_count = 0
    total_steps = []
    invalid_count = 0

    # 3. 使用相同的10組起點
    for w, l in start_cases:

        state, info = env.reset(
            options={
                "initial_w": w,
                "initial_l": l
            }
        )

        # 理論最短路徑：到最近可行解的步數
        min_steps = min(
            abs(w - goal_w) // 10
            + abs(l - goal_l)
            for goal_w, goal_l in feasible_designs
        )

        success = False

        for step in range(env.max_steps):

            # 規則一：功耗超標，就增加 L
            if info["power_mw"] > env.max_power:
                action = 3

            # 規則二：增益不足，就增加 W
            elif info["gain_db"] < env.target_gain:
                action = 1

            else:
                # 目前12組設計不預期進入這裡
                raise RuntimeError(
                    "規則無法處理目前的電路狀態"
                )

            state, reward, terminated, truncated, info = (
                env.step(action)
            )

            if info["invalid_action"]:
                invalid_count += 1

            if terminated:
                success = True
                success_count += 1

            if terminated or truncated:
                break

        total_steps.append(info["steps"])

        print(
            f"起點 W={w:2}, L={l} | "
            f"實際步數={info['steps']} | "
            f"最短步數={min_steps} | "
            f"Success={success}"
        )

    # 4. 統計結果
    success_rate = (
        success_count / len(start_cases) * 100
    )

    print("\n===== Rule-Based 最終結果 =====")
    print("測試起點:", len(start_cases))
    print("成功次數:", success_count)
    print(f"成功率: {success_rate:.1f}%")
    print("平均步數:", round(np.mean(total_steps), 2))
    print("無效 Action:", invalid_count)

    env.close()

