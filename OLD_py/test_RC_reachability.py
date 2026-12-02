
import numpy as np

# 1. 設定參數範圍
resistors = range(1000, 5001, 200)
capacitors = range(5, 21)

# 2. 理論 RC 充電公式
def calculate_vout(r, c):
    capacitance = c * 1e-6
    time = 0.020

    return 5 * (
        1 - np.exp(-time / (r * capacitance))
    )

# 3. 找出符合兩個規格的組合
success_states = []

for r in resistors:
    for c in capacitors:

        vout = calculate_vout(r, c)

        if abs(vout - 3.0) <= 0.1 and c <= 8:
            success_states.append((r, c))

print("符合規格的組合數:", len(success_states))

for r, c in success_states:
    print(
        f"R={r}Ω, C={c}µF, "
        f"Vout={calculate_vout(r, c):.3f}V"
    )

# 4. 檢查每個起點到成功狀態的最短步數
all_steps = []

for r in resistors:
    for c in capacitors:

        min_steps = min(
            abs(r - target_r) // 200
            + abs(c - target_c)
            for target_r, target_c in success_states
        )

        all_steps.append(min_steps)

# 5. 輸出統計
print("--------------------")
print("總初始組合數:", len(all_steps))
print("最大最短步數:", max(all_steps))
print(
    "20 Steps 內可達標:",
    sum(steps <= 20 for steps in all_steps)
)
print(
    "超過 20 Steps 的組合:",
    sum(steps > 20 for steps in all_steps)
)
