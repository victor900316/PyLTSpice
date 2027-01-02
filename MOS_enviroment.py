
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
# 第30課：128組 MOSFET 最佳化環境
# ======================================

class MOSFET128Env(MOSFETEnv):

    def __init__(self):
        super().__init__()

        # 1. 新的參數空間
        self.W_values = list(range(5, 81, 5))
        self.L_values = [0.5 * i for i in range(1, 9)]

        self.all_designs = [
            (w, l)
            for w in self.W_values
            for l in self.L_values
        ]

        # 2. 新的設計規格
        self.target_gain = 16.0
        self.max_power = 1.0
        self.max_steps = 20

        # 3. 五種 Action
        # 0: W-5, 1: W+5
        # 2: L-0.5, 3: L+0.5
        # 4: 保持不變
        self.action_space = spaces.Discrete(5)

        # 4. 七個 State 數值
        self.observation_space = spaces.Box(
            low=np.array(
                [0.0625, 0.125, -1, -1, 0, 0, 0],
                dtype=np.float32
            ),
            high=np.ones(7, dtype=np.float32),
            dtype=np.float32
        )

        self.steps = 0
        self.best_power_mw = None
        self.best_design = None
        self.start_cases = None

    # ==================================
    # State
    # ==================================

    def get_state(self):

        m = self.metrics

        # 還沒有找到可行解時，以1.0作為標記
        best_power = (
            self.best_power_mw
            if self.best_power_mw is not None
            else 1.0
        )

        return np.array([
            self.W / 80,
            self.L / 4,
            np.tanh(
                (m["gain_db"] - self.target_gain) / 10
            ),
            np.tanh(m["power_mw"] - self.max_power),
            np.clip(m["vout_dc"] / 5, 0, 1),
            self.steps / self.max_steps,
            best_power / self.max_power
        ], dtype=np.float32)

    # ==================================
    # Reset
    # ==================================

    def reset(self, seed=None, options=None):

        # 直接初始化 Gymnasium 的隨機產生器
        # 避免呼叫舊版 MOSFETEnv.reset()
        gym.Env.reset(self, seed=seed)

        self.steps = 0

        if options is not None:

            self.W = int(options["initial_w"])
            self.L = float(options["initial_l"])

            if (self.W, self.L) not in self.all_designs:
                raise ValueError("初始 W/L 超出參數空間")

        else:

            # 第一次才搜尋所有未達標起點
            if self.start_cases is None:

                self.start_cases = [
                    (w, l)
                    for w, l in self.all_designs
                    if not self.is_success(
                        self.simulate(w, l)
                    )
                ]

            index = int(
                self.np_random.integers(
                    len(self.start_cases)
                )
            )

            self.W, self.L = self.start_cases[index]

        self.metrics = self.simulate(self.W, self.L)

        # 記錄目前已找到的最佳可行設計
        if self.is_success(self.metrics):
            self.best_power_mw = self.metrics["power_mw"]
            self.best_design = (self.W, self.L)
        else:
            self.best_power_mw = None
            self.best_design = None

        info = {
            "W": self.W,
            "L": self.L,
            **self.metrics,
            "success": self.best_design is not None,
            "best_design": self.best_design,
            "best_power_mw": self.best_power_mw
        }

        return self.get_state(), info

    # ==================================
    # Step
    # ==================================

    def step(self, action):

        action = int(action)

        if not self.action_space.contains(action):
            raise ValueError("不合法的 Action")

        old_w, old_l = self.W, self.L

        wi = self.W_values.index(self.W)
        li = self.L_values.index(self.L)

        if action == 0:
            wi = max(wi - 1, 0)

        elif action == 1:
            wi = min(wi + 1, len(self.W_values) - 1)

        elif action == 2:
            li = max(li - 1, 0)

        elif action == 3:
            li = min(li + 1, len(self.L_values) - 1)

        # Action 4：保持目前設計
        self.W = self.W_values[wi]
        self.L = self.L_values[li]

        self.steps += 1

        invalid_action = (
            action != 4
            and self.W == old_w
            and self.L == old_l
        )

        self.metrics = self.simulate(self.W, self.L)
        m = self.metrics

        feasible = self.is_success(m)

        # 每一步都有小幅成本
        reward = -0.1

        if invalid_action:
            reward -= 0.25

        if feasible:

            # 只有找到更低功耗的可行解才給獎勵
            improved = (
                self.best_power_mw is None
                or m["power_mw"] < self.best_power_mw
            )

            if improved:

                previous = (
                    self.best_power_mw
                    if self.best_power_mw is not None
                    else self.max_power
                )

                # 第一次找到可行解給5分
                if self.best_power_mw is None:
                    reward += 5.0

                # 功耗改善越多，額外獎勵越高
                reward += 10.0 * (
                    previous - m["power_mw"]
                )

                self.best_power_mw = m["power_mw"]
                self.best_design = (self.W, self.L)

        else:

            gain_error = max(
                0.0,
                (self.target_gain - m["gain_db"])
                / self.target_gain
            )

            power_error = max(
                0.0,
                m["power_mw"] - self.max_power
            )

            sat_penalty = (
                0.0 if m["saturation"] else 1.0
            )

            reward -= (
                gain_error + power_error + sat_penalty
            )

        # 不因第一次成功而提前結束
        terminated = False

        # 搜尋到10步後才結束
        truncated = self.steps >= self.max_steps

        info = {
            "W": self.W,
            "L": self.L,
            **m,
            "success": self.best_design is not None,
            "current_feasible": feasible,
            "best_design": self.best_design,
            "best_power_mw": self.best_power_mw,
            "invalid_action": invalid_action,
            "steps": self.steps
        }

        return (
            self.get_state(),
            float(reward),
            terminated,
            bool(truncated),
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

#if __name__ == "__main__":

    # env = MOSFETEnv()

    # # 1. 找出所有符合規格的目標
    # feasible_designs = []

    # # 2. 找出所有未達標的起點
    # start_cases = []

    # for w, l in env.all_designs:

    #     metrics = env.simulate(w, l)

    #     if env.is_success(metrics):
    #         feasible_designs.append((w, l))
    #     else:
    #         start_cases.append((w, l))

    # print("===== Rule-Based Agent 測試 =====")
    # print("未達標初始組合:", len(start_cases))
    # print("符合規格的組合:", feasible_designs)

    # success_count = 0
    # total_steps = []
    # invalid_count = 0

    # # 3. 使用相同的10組起點
    # for w, l in start_cases:

    #     state, info = env.reset(
    #         options={
    #             "initial_w": w,
    #             "initial_l": l
    #         }
    #     )

    #     # 理論最短路徑：到最近可行解的步數
    #     min_steps = min(
    #         abs(w - goal_w) // 10
    #         + abs(l - goal_l)
    #         for goal_w, goal_l in feasible_designs
    #     )

    #     success = False

    #     for step in range(env.max_steps):

    #         # 規則一：功耗超標，就增加 L
    #         if info["power_mw"] > env.max_power:
    #             action = 3

    #         # 規則二：增益不足，就增加 W
    #         elif info["gain_db"] < env.target_gain:
    #             action = 1

    #         else:
    #             # 目前12組設計不預期進入這裡
    #             raise RuntimeError(
    #                 "規則無法處理目前的電路狀態"
    #             )

    #         state, reward, terminated, truncated, info = (
    #             env.step(action)
    #         )

    #         if info["invalid_action"]:
    #             invalid_count += 1

    #         if terminated:
    #             success = True
    #             success_count += 1

    #         if terminated or truncated:
    #             break

    #     total_steps.append(info["steps"])

    #     print(
    #         f"起點 W={w:2}, L={l} | "
    #         f"實際步數={info['steps']} | "
    #         f"最短步數={min_steps} | "
    #         f"Success={success}"
    #     )

    # # 4. 統計結果
    # success_rate = (
    #     success_count / len(start_cases) * 100
    # )

    # print("\n===== Rule-Based 最終結果 =====")
    # print("測試起點:", len(start_cases))
    # print("成功次數:", success_count)
    # print(f"成功率: {success_rate:.1f}%")
    # print("平均步數:", round(np.mean(total_steps), 2))
    # print("無效 Action:", invalid_count)

    # env.close()


# =========================================
# 第30課 Part 1：擴大 MOSFET 設計空間
# =========================================

# if __name__ == "__main__":

#     env = MOSFETEnv()

#     # 1. 新的 W、L 參數範圍（單位：um）
#     W_values = list(range(5, 81, 5))

#     L_values = [
#         0.5, 1.0, 1.5, 2.0,
#         2.5, 3.0, 3.5, 4.0
#     ]

#     # 2. 儲存搜尋結果
#     results = []
#     feasible_designs = []
#     failed_designs = []

#     print("===== 第30課：MOSFET 擴大搜尋 =====")

#     total = len(W_values) * len(L_values)

#     print("W 選項:", len(W_values))
#     print("L 選項:", len(L_values))
#     print("總設計組合:", total)

#     # 3. 測試所有 128 組 W/L
#     for W in W_values:

#         for L in L_values:

#             try:
#                 metrics = env.simulate(W, L)

#                 gain = float(metrics["gain_db"])
#                 power = float(metrics["power_mw"])
#                 vout = float(metrics["vout_dc"])

#                 # 檢查模擬數值是否有效
#                 if not np.all(
#                     np.isfinite([gain, power, vout])
#                 ):
#                     raise ValueError("模擬結果包含非有限數值")

#                 success = env.is_success(metrics)

#                 result = {
#                     "W": W,
#                     "L": L,
#                     "Gain": gain,
#                     "Power": power,
#                     "Vout": vout,
#                     "Success": success
#                 }

#                 results.append(result)

#                 if success:
#                     feasible_designs.append(result)

#             except Exception as error:

#                 print(
#                     f"模擬失敗 W={W}, L={L}: {error}"
#                 )

#                 failed_designs.append((W, L))

#     # ======================================
#     # 4. 統計搜尋結果
#     # ======================================

#     print("\n===== 搜尋結果統計 =====")

#     print("總設計組合:", total)
#     print("成功模擬組合:", len(results))
#     print("模擬失敗組合:", len(failed_designs))
#     print("符合規格組合:", len(feasible_designs))

#     if results:

#         print(
#             "符合規格比例:",
#             f"{len(feasible_designs)/len(results)*100:.2f}%"
#         )

#     # ======================================
#     # 5. 顯示符合規格的設計
#     # ======================================

#     if feasible_designs:

#         # 依照功耗由低到高排序
#         feasible_designs.sort(
#             key=lambda x: x["Power"]
#         )

#         print("\n===== 功耗最低的前 10 組 =====")

#         for result in feasible_designs[:10]:

#             print(
#                 f"W={result['W']:2}um, "
#                 f"L={result['L']:.1f}um, "
#                 f"Gain={result['Gain']:.3f}dB, "
#                 f"Power={result['Power']:.4f}mW, "
#                 f"Vout={result['Vout']:.3f}V"
#             )

#     else:

#         print("\n沒有找到符合規格的設計！")

#     # ======================================
#     # 6. 統計各 L 的可行解數量
#     # ======================================

#     print("\n===== 各 L 尺寸可行解數量 =====")

#     for L in L_values:

#         count = sum(
#             1 for result in feasible_designs
#             if result["L"] == L
#         )

#         print(f"L={L:.1f}um: {count} 組")

#     env.close()
#     print("\n第30課 Part 1 測試完成！")
#     # ======================================
#     # 第30課 Part 2：儲存結果與可行區域圖
#     # ======================================
#     import csv
#     import matplotlib.pyplot as plt

#     folder = Path(__file__).resolve().parent

#     # 1. 儲存全部128組數據為CSV
#     csv_path = folder / "MOS_128_results.csv"

#     with csv_path.open(
#         "w", newline="", encoding="utf-8-sig"
#     ) as file:

#         writer = csv.DictWriter(
#             file,
#             fieldnames=[
#                 "W", "L", "Gain",
#                 "Power", "Vout", "Success"
#             ]
#         )

#         writer.writeheader()
#         writer.writerows(results)

#     print("\nCSV 已儲存:", csv_path)

#     # 2. 建立可行解矩陣
#     # 列代表L，欄代表W
#     grid = np.zeros(
#         (len(L_values), len(W_values)),
#         dtype=int
#     )

#     for result in results:

#         w_index = W_values.index(result["W"])
#         l_index = L_values.index(result["L"])

#         grid[l_index, w_index] = int(
#             result["Success"]
#         )

#     # 3. 繪製可行區域圖
#     fig, ax = plt.subplots(figsize=(11, 5))

#     ax.imshow(
#         grid,
#         origin="lower",
#         aspect="auto",
#         cmap="Greys",
#         vmin=0,
#         vmax=1
#     )

#     ax.set_xticks(range(len(W_values)))
#     ax.set_xticklabels(W_values)

#     ax.set_yticks(range(len(L_values)))
#     ax.set_yticklabels(L_values)

#     ax.set_xlabel("W (um)")
#     ax.set_ylabel("L (um)")

#     ax.set_title(
#         "MOSFET Feasible Design Map"
#     )

#     # 4. 標註16組可行解
#     for result in feasible_designs:

#         w_index = W_values.index(result["W"])
#         l_index = L_values.index(result["L"])

#         ax.text(
#             w_index,
#             l_index,
#             "✓",
#             ha="center",
#             va="center",
#             color="white",
#             fontsize=12
#         )

#     fig.tight_layout()

#     image_path = folder / "MOS_128_feasible.png"

#     fig.savefig(image_path, dpi=200)

#     print("可行區域圖已儲存:", image_path)

#     plt.show()

#     # 5. 觀察可行解的W/L範圍
#     feasible_ratios = [
#         result["W"] / result["L"]
#         for result in feasible_designs
#     ]

#     print("\n===== W/L 比例分析 =====")
#     print("最小可行 W/L:", min(feasible_ratios))
#     print("最大可行 W/L:", max(feasible_ratios))


# ======================================
# 第30課 Part 3：Gain 與 Power 最佳化
# ======================================
# if __name__ == "__main__":

#     import csv
#     import matplotlib.pyplot as plt

#     folder = Path(__file__).resolve().parent
#     csv_path = folder / "MOS_128_results.csv"

#     if not csv_path.is_file():
#         raise FileNotFoundError(
#             f"找不到 CSV 檔案：{csv_path}"
#         )

#     # 1. 讀取之前的128組模擬結果
#     results = []

#     with csv_path.open(
#         "r", encoding="utf-8-sig", newline=""
#     ) as file:

#         reader = csv.DictReader(file)

#         for row in reader:

#             results.append({
#                 "W": float(row["W"]),
#                 "L": float(row["L"]),
#                 "Gain": float(row["Gain"]),
#                 "Power": float(row["Power"]),
#                 "Vout": float(row["Vout"])
#             })

#     print("===== 第30課 Part 3 =====")
#     print("讀取設計組合:", len(results))

#     # 2. 定義四種增益要求
#     gain_targets = [15, 16, 17, 18]
#     max_power = 1.0

#     best_designs = {}

#     for target in gain_targets:

#         # 3. 挑選符合新規格的設計
#         feasible = [
#             r for r in results
#             if r["Gain"] >= target
#             and r["Power"] <= max_power
#             and r["Vout"] >= 0.5
#         ]

#         print("\n========================")
#         print(f"Gain 最低要求：{target} dB")
#         print("可行設計數量:", len(feasible))

#         if feasible:

#             # 4. 找到最低功耗設計
#             best = min(
#                 feasible,
#                 key=lambda r: r["Power"]
#             )

#             best_designs[target] = best

#             print(
#                 f"最佳尺寸：W={best['W']:g}um, "
#                 f"L={best['L']:g}um"
#             )
#             print(
#                 f"Gain = {best['Gain']:.3f} dB"
#             )
#             print(
#                 f"Power = {best['Power']:.4f} mW"
#             )
#             print(
#                 f"W/L = {best['W']/best['L']:.3f}"
#             )

#         else:
#             print("此規格沒有可行解！")

#     # ======================================
#     # 5. 畫 Gain-Power 關係圖
#     # ======================================

#     fig, ax = plt.subplots(figsize=(9, 6))

#     gains = [r["Gain"] for r in results]
#     powers = [r["Power"] for r in results]

#     ax.scatter(
#         gains, powers,
#         color="gray",
#         alpha=0.45,
#         label="All Designs"
#     )

#     # 畫出原本的規格限制
#     ax.axvline(
#         15,
#         color="blue",
#         linestyle="--",
#         label="Gain >= 15 dB"
#     )

#     ax.axhline(
#         1.0,
#         color="red",
#         linestyle="--",
#         label="Power <= 1 mW"
#     )

#     # 標註各種Gain要求的最低功耗設計
#     for target, best in best_designs.items():

#         ax.scatter(
#             best["Gain"],
#             best["Power"],
#             marker="*",
#             s=180,
#             label=f"Best Gain >= {target} dB"
#         )

#     ax.set_xlabel("Gain (dB)")
#     ax.set_ylabel("Power (mW)")
#     ax.set_title("MOSFET Gain-Power Tradeoff")
#     ax.grid(True, alpha=0.3)
#     ax.legend()

#     fig.tight_layout()

#     image_path = folder / "MOS_gain_power_tradeoff.png"

#     fig.savefig(image_path, dpi=200)

#     print("\n圖表已儲存:", image_path)

#     plt.show()

#     print("\n第30課 Part 3 完成！")


# ======================================
# 第30課 Part 4：新 Reward 測試
# ======================================

# if __name__ == "__main__":

#     import csv

#     folder = Path(__file__).resolve().parent
#     csv_path = folder / "MOS_128_results.csv"

#     # 1. 讀取模擬結果
#     results = {}

#     with csv_path.open(
#         "r", encoding="utf-8-sig", newline=""
#     ) as file:

#         reader = csv.DictReader(file)

#         for row in reader:

#             key = (
#                 float(row["W"]),
#                 float(row["L"])
#             )

#             results[key] = {
#                 "gain": float(row["Gain"]),
#                 "power": float(row["Power"]),
#                 "vout": float(row["Vout"])
#             }

#     # 2. 新的設計規格
#     target_gain = 16.0
#     max_power = 1.0

#     # 3. 新 Reward 函式
#     def calculate_reward(metrics):

#         gain = metrics["gain"]
#         power = metrics["power"]
#         vout = metrics["vout"]

#         gain_error = max(
#             0.0, (target_gain - gain) / target_gain
#         )

#         power_error = max(
#             0.0, power - max_power
#         )

#         saturation_penalty = (
#             0.0 if vout >= 0.5 else 1.0
#         )

#         success = (
#             gain >= target_gain
#             and power <= max_power
#             and vout >= 0.5
#         )

#         if success:
#             reward = 5.0 + 10.0 * (1.0 - power)

#         else:
#             reward = -(
#                 gain_error
#                 + power_error
#                 + saturation_penalty
#             )

#         return reward, success

#     # 4. 測試五組設計
#     test_cases = [
#         (25, 2.0),
#         (35, 2.5),
#         (30, 2.0),
#         (45, 4.0),
#         (40, 2.0)
#     ]

#     print("===== 第30課 新 Reward 測試 =====")

#     for w, l in test_cases:

#         metrics = results[(float(w), float(l))]

#         reward, success = calculate_reward(metrics)

#         print(
#             f"W={w}, L={l} | "
#             f"Gain={metrics['gain']:.3f} | "
#             f"Power={metrics['power']:.4f} | "
#             f"Reward={reward:.3f} | "
#             f"Success={success}"
#         )

# ======================================
# 第30課 Part 5：測試新環境
# ======================================

# if __name__ == "__main__":

#     from stable_baselines3.common.env_checker import check_env

#     env = MOSFET128Env()

#     print("===== 新版 MOSFET 環境測試 =====")

#     state, info = env.reset(
#         options={
#             "initial_w": 20,
#             "initial_l": 2.0
#         }
#     )

#     print("初始 State:", state)
#     print("State 長度:", len(state))
#     print("Action 數量:", env.action_space.n)

#     # W 從20增加到25
#     state, reward, terminated, truncated, info = (
#         env.step(1)
#     )

#     print("\n===== Action 1 測試 =====")
#     print("W:", info["W"])
#     print("L:", info["L"])
#     print("Gain:", round(info["gain_db"], 3))
#     print("Power:", round(info["power_mw"], 4))
#     print("Reward:", round(reward, 3))
#     print("Success:", info["success"])
#     print("Best Design:", info["best_design"])
#     print("Best Power:", info["best_power_mw"])
#     print("Terminated:", terminated)
#     print("Truncated:", truncated)
#     print(
#         "State Valid:",
#         env.observation_space.contains(state)
#     )

#     # 官方環境檢查
#     print("\n===== check_env =====")

#     check_env(
#         env,
#         warn=True,
#         skip_render_check=True
#     )

#     print("check_env 通過！")

#     env.close()

# ==========================================
# 第30課 Part 5：最佳功耗更新測試
# ==========================================

# if __name__ == "__main__":

#     env = MOSFET128Env()

#     # ======================================
#     # 測試 A：找到更低功耗的可行設計
#     # ======================================

#     print("===== 測試 A：最佳功耗更新 =====")

#     state, info = env.reset(
#         options={
#             "initial_w": 30,
#             "initial_l": 2.0
#         }
#     )

#     print("初始 W:", info["W"])
#     print("初始 L:", info["L"])
#     print("初始 Best Power:", info["best_power_mw"])

#     initial_best = info["best_power_mw"]

#     actions = [0, 0, 1, 4]

#     for action in actions:

#         state, reward, terminated, truncated, info = (
#             env.step(action)
#         )

#         print("\n------------------------")
#         print("Step:", info["steps"])
#         print("Action:", action)
#         print("W:", info["W"])
#         print("L:", info["L"])
#         print("Gain:", round(info["gain_db"], 3))
#         print("Power:", round(info["power_mw"], 4))
#         print("Reward:", round(reward, 3))
#         print("Current Feasible:", info["current_feasible"])
#         print("Ever Success:", info["success"])
#         print("Best Design:", info["best_design"])
#         print("Best Power:", round(info["best_power_mw"], 4))
#         print("State Valid:", env.observation_space.contains(state))

#         if info["steps"] == 1:
#             assert info["best_power_mw"] < initial_best
#             improved_best = info["best_power_mw"]

#         else:
#             assert np.isclose(
#                 info["best_power_mw"],
#                 improved_best
#             )

#         if terminated or truncated:
#             break

#     # ======================================
#     # 測試 B：第一次找到可行解
#     # ======================================

#     print("\n===== 測試 B：第一次成功 =====")

#     state, info = env.reset(
#         options={
#             "initial_w": 20,
#             "initial_l": 2.0
#         }
#     )

#     print("初始 Best Power:", info["best_power_mw"])

#     state, reward, terminated, truncated, info = (
#         env.step(1)
#     )

#     print("W:", info["W"])
#     print("L:", info["L"])
#     print("Reward:", round(reward, 3))
#     print("Success:", info["success"])
#     print("Best Design:", info["best_design"])
#     print("Best Power:", round(info["best_power_mw"], 4))

#     env.close()

#     print("\n最佳化環境測試完成！")


# ==========================================
# 第30課 Part 7：Random Agent Baseline
# ==========================================

# if __name__ == "__main__":

#     env = MOSFET128Env()

#     rng = np.random.default_rng(2027)
#     repeats = 10

#     # 1. 找出未達標起點及全域最低功耗
#     start_cases = []
#     feasible_powers = []

#     for w, l in env.all_designs:

#         metrics = env.simulate(w, l)

#         if env.is_success(metrics):
#             feasible_powers.append(metrics["power_mw"])
#         else:
#             start_cases.append((w, l))

#     optimal_power = min(feasible_powers)

#     print("===== Random Agent 128組測試 =====")
#     print("未達標起點:", len(start_cases))
#     print("每個起點重複:", repeats)

#     # 2. 統計變數
#     total_episodes = 0
#     success_count = 0
#     optimal_count = 0
#     invalid_count = 0

#     best_powers = []
#     first_success_steps = []

#     action_counts = np.zeros(5, dtype=int)

#     # 3. 開始測試
#     for w, l in start_cases:

#         for episode in range(repeats):

#             state, info = env.reset(
#                 options={
#                     "initial_w": w,
#                     "initial_l": l
#                 }
#             )

#             total_episodes += 1
#             first_success = None

#             for step in range(env.max_steps):

#                 # Random Agent 選擇動作
#                 action = int(
#                     rng.integers(0, env.action_space.n)
#                 )

#                 action_counts[action] += 1

#                 state, reward, terminated, truncated, info = (
#                     env.step(action)
#                 )

#                 if info["invalid_action"]:
#                     invalid_count += 1

#                 # 記錄第一次找到可行解的步數
#                 if info["success"] and first_success is None:
#                     first_success = info["steps"]

#                 if terminated or truncated:
#                     break

#             # 4. 統計每回合結果
#             if info["success"]:

#                 success_count += 1

#                 power = float(info["best_power_mw"])

#                 best_powers.append(power)
#                 first_success_steps.append(first_success)

#                 if np.isclose(
#                     power,
#                     optimal_power,
#                     atol=1e-5,
#                     rtol=0
#                 ):
#                     optimal_count += 1

#     # 5. 輸出結果
#     print("\n===== Random128 最終測試結果 =====")

#     print("總測試回合:", total_episodes)
#     print("成功次數:", success_count)

#     print(
#         "成功率:",
#         f"{success_count / total_episodes * 100:.1f}%"
#     )

#     print("找到全域最佳解次數:", optimal_count)

#     print(
#         "全域最佳解命中率:",
#         f"{optimal_count / total_episodes * 100:.1f}%"
#     )

#     if best_powers:

#         avg_power = float(np.mean(best_powers))

#         print(
#             "成功回合平均最佳功耗:",
#             round(avg_power, 4),
#             "mW"
#         )

#         print(
#             "平均首次達標步數:",
#             round(float(np.mean(first_success_steps)), 2)
#         )

#         print(
#             "平均功耗差距:",
#             round(
#                 (avg_power - optimal_power)
#                 / optimal_power * 100,
#                 2
#             ),
#             "%"
#         )

#     else:
#         print("沒有成功回合，無法計算平均最佳功耗")

#     print("無效 Action 次數:", invalid_count)

#     print("\nAction 分布:")

#     for action in range(5):
#         print(
#             f"Action {action}: {action_counts[action]} 次"
#         )

#     env.close()
#     print("\nRandom128 測試完成！")

# ======================================
# 第30課 Part 8：Rule-Based Baseline
# ======================================

# if __name__ == "__main__":

#     env = MOSFET128Env()

#     # 1. 找出未達標起點與全域最佳功耗
#     start_cases = []
#     feasible_powers = []

#     for w, l in env.all_designs:

#         metrics = env.simulate(w, l)

#         if env.is_success(metrics):
#             feasible_powers.append(metrics["power_mw"])
#         else:
#             start_cases.append((w, l))

#     optimal_power = min(feasible_powers)

#     # 2. 統計變數
#     success_count = 0
#     optimal_count = 0
#     invalid_count = 0

#     best_powers = []
#     first_success_steps = []
#     action_counts = np.zeros(5, dtype=int)

#     print("===== Rule-Based 128組測試 =====")
#     print("未達標起點:", len(start_cases))

#     # 3. 測試全部116組起點
#     for w, l in start_cases:

#         state, info = env.reset(
#             options={
#                 "initial_w": w,
#                 "initial_l": l
#             }
#         )

#         first_success = None

#         for step in range(env.max_steps):

#             # 增益不足：優先增加 W
#             if info["gain_db"] < env.target_gain:

#                 if env.W < max(env.W_values):
#                     action = 1
#                 else:
#                     action = 2

#             # 功耗超標或工作區域不符
#             elif (
#                 info["power_mw"] > env.max_power
#                 or not info["saturation"]
#             ):

#                 if env.L < max(env.L_values):
#                     action = 3
#                 else:
#                     action = 0

#             # 已符合規格：保持不變
#             else:
#                 action = 4

#             action_counts[action] += 1

#             state, reward, terminated, truncated, info = (
#                 env.step(action)
#             )

#             if info["invalid_action"]:
#                 invalid_count += 1

#             if info["success"] and first_success is None:
#                 first_success = info["steps"]

#             if terminated or truncated:
#                 break

#         # 4. 統計每回合最佳設計
#         if info["success"]:

#             success_count += 1

#             power = float(info["best_power_mw"])
#             best_powers.append(power)
#             first_success_steps.append(first_success)

#             if np.isclose(
#                 power,
#                 optimal_power,
#                 atol=1e-5,
#                 rtol=0
#             ):
#                 optimal_count += 1

#     # ======================================
#     # 5. 顯示測試結果
#     # ======================================

#     total_cases = len(start_cases)

#     print("\n===== Rule-Based128 最終測試結果 =====")

#     print("測試起點:", total_cases)
#     print("成功次數:", success_count)
#     print(
#         "成功率:",
#         f"{success_count / total_cases * 100:.1f}%"
#     )

#     print("找到全域最佳解次數:", optimal_count)
#     print(
#         "全域最佳解命中率:",
#         f"{optimal_count / total_cases * 100:.1f}%"
#     )

#     if best_powers:

#         avg_power = float(np.mean(best_powers))

#         print(
#             "成功回合平均最佳功耗:",
#             round(avg_power, 4),
#             "mW"
#         )

#         print(
#             "平均首次達標步數:",
#             round(float(np.mean(first_success_steps)), 2)
#         )

#         gap = (
#             (avg_power - optimal_power)
#             / optimal_power * 100
#         )

#         print(
#             "平均功耗差距:",
#             round(float(gap), 2),
#             "%"
#         )

#     else:
#         print("沒有成功回合")

#     print("無效 Action 次數:", invalid_count)

#     print("\nAction 分布:")

#     for action in range(5):
#         print(
#             f"Action {action}: "
#             f"{action_counts[action]} 次"
#         )

#     env.close()

#     print("\nRule-Based128 測試完成！")


# ===========================================
# 第30課 Part 10：三個PPO模型逐起點分析
# ===========================================

# if __name__ == "__main__":

#     import csv
#     from stable_baselines3 import PPO

#     folder = Path(__file__).resolve().parent
#     model_folder = folder / "models"

#     env = MOSFET128Env()

#     # =======================================
#     # 1. 從CSV還原128組模擬結果到Cache
#     # =======================================

#     csv_path = folder / "MOS_128_results.csv"

#     with csv_path.open(
#         "r", encoding="utf-8-sig", newline=""
#     ) as file:

#         reader = csv.DictReader(file)

#         for row in reader:

#             w = int(float(row["W"]))
#             l = float(row["L"])
#             vout = float(row["Vout"])

#             id_a = (env.VDD - vout) / env.RD

#             env.cache[(w, l)] = {
#                 "gain_db": float(row["Gain"]),
#                 "power_mw": float(row["Power"]),
#                 "vout_dc": vout,
#                 "id_ma": id_a * 1000,
#                 "saturation": bool(vout >= 0.5)
#             }

#     assert len(env.cache) == 128

#     print("已載入128組模擬資料")

#     # =======================================
#     # 2. 建立未達標起點與全域最佳值
#     # =======================================

#     start_cases = []
#     feasible_powers = []

#     for w, l in env.all_designs:

#         m = env.simulate(w, l)

#         if env.is_success(m):
#             feasible_powers.append(m["power_mw"])
#         else:
#             start_cases.append((w, l))

#     optimal_power = min(feasible_powers)

#     print("測試起點數:", len(start_cases))
#     print("全域最佳功耗:", round(optimal_power, 4))

#     # =======================================
#     # 3. 載入三個已訓練模型
#     # =======================================

#     seeds = [42, 123, 2026]

#     records = []

#     for seed in seeds:

#         model_path = (
#             model_folder /
#             f"MOS_PPO128_seed{seed}_20000.zip"
#         )

#         model = PPO.load(
#             str(model_path), device="cpu"
#         )

#         success_count = 0
#         optimal_count = 0

#         # ===================================
#         # 4. 從全部116組起點測試
#         # ===================================

#         for w, l in start_cases:

#             state, info = env.reset(
#                 options={
#                     "initial_w": w,
#                     "initial_l": l
#                 }
#             )

#             first_success_step = None

#             for step in range(env.max_steps):

#                 action, _ = model.predict(
#                     state, deterministic=True
#                 )

#                 state, reward, terminated, truncated, info = (
#                     env.step(int(action))
#                 )

#                 if (
#                     info["success"]
#                     and first_success_step is None
#                 ):
#                     first_success_step = info["steps"]

#                 if terminated or truncated:
#                     break

#             success = bool(info["success"])
#             best = info["best_design"]
#             power = info["best_power_mw"]

#             hit = (
#                 power is not None
#                 and np.isclose(
#                     power, optimal_power,
#                     atol=1e-5, rtol=0
#                 )
#             )

#             success_count += int(success)
#             optimal_count += int(hit)

#             records.append({
#                 "Seed": seed,
#                 "Initial_W": w,
#                 "Initial_L": l,
#                 "Success": success,
#                 "Best_W": best[0] if best else "",
#                 "Best_L": best[1] if best else "",
#                 "Best_Power": power if power is not None else "",
#                 "Optimal_Hit": bool(hit),
#                 "First_Success_Step": (
#                     first_success_step
#                     if first_success_step is not None
#                     else ""
#                 )
#             })

#         print(
#             f"Seed {seed}: "
#             f"Success={success_count}/116, "
#             f"Optimal={optimal_count}/116"
#         )

#     # =======================================
#     # 5. 儲存所有逐起點結果
#     # =======================================

#     output_path = (
#         folder / "MOS_PPO128_comparison.csv"
#     )

#     with output_path.open(
#         "w", encoding="utf-8-sig", newline=""
#     ) as file:

#         writer = csv.DictWriter(
#             file, fieldnames=list(records[0].keys())
#         )

#         writer.writeheader()
#         writer.writerows(records)

#     print("\n===== 完成 =====")
#     print("總記錄數:", len(records))
#     print("CSV位置:", output_path)

#     env.close()


# ======================================
# 第31課 Part 1：分析困難初始狀態
# ======================================

# if __name__ == "__main__":

#     import csv
#     from collections import defaultdict

#     folder = Path(__file__).resolve().parent
#     csv_path = folder / "MOS_PPO128_comparison.csv"

#     # 1. 讀取三個 PPO 模型的評估結果
#     cases = defaultdict(list)

#     with csv_path.open(
#         "r", encoding="utf-8-sig", newline=""
#     ) as file:

#         reader = csv.DictReader(file)

#         for row in reader:

#             initial = (
#                 float(row["Initial_W"]),
#                 float(row["Initial_L"])
#             )

#             cases[initial].append({
#                 "seed": int(row["Seed"]),
#                 "power": float(row["Best_Power"]),
#                 "hit": (
#                     row["Optimal_Hit"].strip().lower()
#                     == "true"
#                 ),
#                 "steps": int(row["First_Success_Step"])
#             })

#     # ======================================
#     # 2. 統計每組起點的最佳解命中次數
#     # ======================================

#     hit_distribution = {
#         0: 0,
#         1: 0,
#         2: 0,
#         3: 0
#     }

#     difficult_cases = []

#     for initial, records in cases.items():

#         hits = sum(r["hit"] for r in records)

#         hit_distribution[hits] += 1

#         avg_power = sum(
#             r["power"] for r in records
#         ) / len(records)

#         if hits == 0:
#             difficult_cases.append(
#                 (initial, avg_power)
#             )

#     print("===== 第31課 PPO 困難起點分析 =====")
#     print("初始設計總數:", len(cases))

#     for hits in range(4):
#         print(
#             f"{hits}/3 個模型找到最佳解："
#             f"{hit_distribution[hits]} 組起點"
#         )

#     # ======================================
#     # 3. 列出最困難的10組初始電路
#     # ======================================

#     difficult_cases.sort(
#         key=lambda x: x[1],
#         reverse=True
#     )

#     print("\n===== 最困難的前10組起點 =====")

#     for initial, avg_power in difficult_cases[:10]:

#         w, l = initial

#         print(
#             f"W={w:g}um, "
#             f"L={l:g}um, "
#             f"三個模型平均最佳功耗="
#             f"{avg_power:.4f}mW"
#         )

#     print("\n第31課 Part 1 完成！")


# ======================================
# 第31課 Part 2：PPO Action 路徑分析
# ======================================

# if __name__ == "__main__":

#     import csv
#     from stable_baselines3 import PPO

#     folder = Path(__file__).resolve().parent
#     env = MOSFET128Env()

#     # 1. 使用已儲存的128組模擬資料
#     csv_path = folder / "MOS_128_results.csv"

#     with csv_path.open(
#         "r", encoding="utf-8-sig", newline=""
#     ) as file:

#         reader = csv.DictReader(file)

#         for row in reader:

#             w = int(float(row["W"]))
#             l = float(row["L"])
#             vout = float(row["Vout"])

#             id_a = (env.VDD - vout) / env.RD

#             env.cache[(w, l)] = {
#                 "gain_db": float(row["Gain"]),
#                 "power_mw": float(row["Power"]),
#                 "vout_dc": vout,
#                 "id_ma": id_a * 1000,
#                 "saturation": bool(vout >= 0.5)
#             }

#     assert len(env.cache) == 128

#     # 2. 固定同一組困難起點
#     initial_w = 5
#     initial_l = 2.5

#     print("===== 第31課 PPO Action 路徑 =====")
#     print(f"初始 W={initial_w}, L={initial_l}")

#     # 3. 比較三個模型
#     for seed in [42, 123, 2026]:

#         model_path = (
#             folder / "models" /
#             f"MOS_PPO128_seed{seed}_20000.zip"
#         )

#         model = PPO.load(
#             str(model_path),
#             device="cpu"
#         )

#         state, info = env.reset(
#             options={
#                 "initial_w": initial_w,
#                 "initial_l": initial_l
#             }
#         )

#         actions = []
#         improvements = []
#         visited = {(env.W, env.L)}
#         repeated_states = 0
#         first_success = None

#         # 4. 記錄20步內的行為
#         for step in range(env.max_steps):

#             action, _ = model.predict(
#                 state,
#                 deterministic=True
#             )

#             action = int(action)
#             actions.append(action)

#             previous_best = info["best_power_mw"]

#             state, reward, terminated, truncated, info = (
#                 env.step(action)
#             )

#             design = (info["W"], info["L"])

#             if design in visited:
#                 repeated_states += 1

#             visited.add(design)

#             if info["success"] and first_success is None:
#                 first_success = info["steps"]

#             new_best = info["best_power_mw"]

#             if new_best is not None and (
#                 previous_best is None
#                 or new_best < previous_best - 1e-8
#             ):
#                 improvements.append(
#                     (
#                         info["steps"],
#                         design,
#                         round(float(new_best), 4)
#                     )
#                 )

#             if terminated or truncated:
#                 break

#         # 5. 只輸出關鍵資訊
#         print(f"\n===== Seed {seed} =====")

#         print("Action 路徑:", actions)

#         print("首次達標步數:", first_success)

#         print("最佳解更新紀錄:")
#         for record in improvements:
#             print("  Step, 設計, Power =", record)

#         print("最終最佳設計:", info["best_design"])
#         print(
#             "最終最佳功耗:",
#             round(float(info["best_power_mw"]), 4)
#             if info["best_power_mw"] is not None
#             else None
#         )

#         print("重複造訪狀態次數:", repeated_states)

#     env.close()

#     print("\nAction 路徑分析完成！")


# ======================================
# 第31課 Part 3：Reward 路徑比較
# ======================================

# if __name__ == "__main__":

#     import csv

#     env = MOSFET128Env()

#     folder = Path(__file__).resolve().parent
#     csv_path = folder / "MOS_128_results.csv"

#     # ==================================
#     # 1. 載入128組模擬結果
#     # ==================================

#     with csv_path.open(
#         "r", encoding="utf-8-sig", newline=""
#     ) as file:

#         reader = csv.DictReader(file)

#         for row in reader:

#             w = int(float(row["W"]))
#             l = float(row["L"])
#             vout = float(row["Vout"])

#             id_a = (env.VDD - vout) / env.RD

#             env.cache[(w, l)] = {
#                 "gain_db": float(row["Gain"]),
#                 "power_mw": float(row["Power"]),
#                 "vout_dc": vout,
#                 "id_ma": id_a * 1000,
#                 "saturation": bool(vout >= 0.5)
#             }

#     print("已載入模擬資料:", len(env.cache))

#     # ==================================
#     # 2. 設定三條測試路徑
#     # ==================================

#     test_paths = {
#         "A_PPO重複移動":
#             [1] * 7 + [0, 1] * 6 + [0],

#         "B_達標後保持":
#             [1] * 6 + [4] * 14,

#         "C_最低功耗路徑":
#             [1] * 4 + [2] + [4] * 15
#     }

#     gamma = 0.99

#     # ==================================
#     # 3. 測試每一條路徑
#     # ==================================

#     for name, actions in test_paths.items():

#         state, info = env.reset(
#             options={
#                 "initial_w": 5,
#                 "initial_l": 2.5
#             }
#         )

#         total_reward = 0.0
#         first_success = None

#         print("\n========================")
#         print("路徑:", name)

#         for t, action in enumerate(actions):

#             state, reward, terminated, truncated, info = (
#                 env.step(action)
#             )

#             # 折扣累積Reward
#             total_reward += (
#                 gamma ** t
#             ) * reward

#             if info["success"] and first_success is None:
#                 first_success = info["steps"]

#             if terminated or truncated:
#                 break

#         print("首次成功步數:", first_success)
#         print("最終 W:", info["W"])
#         print("最終 L:", info["L"])
#         print("最佳設計:", info["best_design"])

#         print(
#             "最佳功耗:",
#             round(info["best_power_mw"], 4)
#             if info["best_power_mw"] is not None
#             else None
#         )

#         print(
#             "折扣累積 Reward:",
#             round(total_reward, 4)
#         )

#         print("執行步數:", info["steps"])
#         print("Truncated:", truncated)

#     env.close()

#     print("\nReward 路徑比較完成！")


# ======================================
# 第31課 Part 4：PPO Action 機率分析
# ======================================

if __name__ == "__main__":

    import csv
    import torch
    from stable_baselines3 import PPO

    folder = Path(__file__).resolve().parent
    env = MOSFET128Env()

    # 1. 載入128組模擬結果
    csv_path = folder / "MOS_128_results.csv"

    with csv_path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            w = int(float(row["W"]))
            l = float(row["L"])
            vout = float(row["Vout"])

            id_a = (env.VDD - vout) / env.RD

            env.cache[(w, l)] = {
                "gain_db": float(row["Gain"]),
                "power_mw": float(row["Power"]),
                "vout_dc": vout,
                "id_ma": id_a * 1000,
                "saturation": bool(vout >= 0.5)
            }

    assert len(env.cache) == 128

    # 2. 建立兩個測試 State
    test_states = {}

    for steps in [4, 6]:

        state, info = env.reset(
            options={
                "initial_w": 5,
                "initial_l": 2.5
            }
        )

        # 連續增加W
        for _ in range(steps):
            state, reward, terminated, truncated, info = (
                env.step(1)
            )

        test_states[steps] = state.copy()

        print(
            f"State {steps}: "
            f"W={info['W']}, L={info['L']}, "
            f"Best Power={info['best_power_mw']}"
        )

    # 3. 載入三個模型並讀取Action機率
    action_names = [
        "W-5",
        "W+5",
        "L-0.5",
        "L+0.5",
        "Hold"
    ]

    for seed in [42, 123, 2026]:

        model_path = (
            folder / "models" /
            f"MOS_PPO128_seed{seed}_20000.zip"
        )

        model = PPO.load(
            str(model_path),
            device="cpu"
        )

        print(f"\n===== Seed {seed} =====")

        for steps, state in test_states.items():

            # 將State轉成PyTorch Tensor
            obs_tensor, _ = (
                model.policy.obs_to_tensor(state)
            )

            # 取得Policy輸出的Action機率
            with torch.no_grad():

                distribution = (
                    model.policy.get_distribution(
                        obs_tensor
                    )
                )

                probabilities = (
                    distribution.distribution.probs
                    .cpu()
                    .numpy()[0]
                )

            chosen_action = int(
                np.argmax(probabilities)
            )

            print(
                f"\nState Step {steps} "
                f"最偏好的Action: {chosen_action}"
            )

            for action, probability in enumerate(
                probabilities
            ):

                print(
                    f"Action {action} "
                    f"({action_names[action]}): "
                    f"{probability*100:.2f}%"
                )

    env.close()

    print("\nAction 機率分析完成！")


