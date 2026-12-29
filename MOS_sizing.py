
from pathlib import Path
import numpy as np

from PyLTSpice import (
    SpiceEditor,
    SimRunner,
    LTspice,
    RawRead
)

# ========================================
# 1. 設定電路檔案位置
# ========================================
# =====================================
# 指定 LTspice 執行檔位置
# =====================================

ltspice_path = Path(r"D:\LTspice.exe")

if not ltspice_path.is_file():
    raise FileNotFoundError(
        f"找不到 LTspice 執行檔：{ltspice_path}"
    )

LTspice.create_from(ltspice_path)

print("LTspice 路徑設定成功！")

folder = Path(__file__).resolve().parent
circuit = folder / "MOS_CS.asc"
editor = SpiceEditor(str(circuit))

runner = SimRunner(
    output_folder=str(folder / "simulation_results"),
    simulator=LTspice
)

# ========================================
# 2. 設定MOSFET 設計參數空間
# ========================================
W_List = [10,20,30,40]
L=2

results= []

# ========================================
# 3. 自動掃描不同　Ｗ
# ========================================

for W in W_List:
    print(f"\n正在模擬 W={W}um, L={L}um")

    editor.set_component_parameters(
        "M1",
        w=f"{W}u",
        l=f"{L}u"
    )

    raw_file, log_file = runner.run_now(
        editor,
        run_filename=f"MOS_W{W}_L{L}.net"
    )
    
    if raw_file is None or log_file is None:
        raise RuntimeError(
        f"W={W}um 模擬失敗"
    )
# 使用上次成功的 AC RAW 讀取方式
    ac_raw = Path(log_file).with_suffix(".raw")
    raw = RawRead(str(ac_raw))

    frequency = np.asarray(
        raw.get_trace("frequency").get_wave()
    ).real

    vin = np.asarray(
        raw.get_trace("V(vin)").get_wave()
    )

    vout = np.asarray(
        raw.get_trace("V(vout)").get_wave()
    )

# 找到最接近 1kHz 的頻率
    index = np.argmin(np.abs(frequency - 1000))

# 計算增益
    gain = vout[index] / vin[index]

    gain_db = 20 * np.log10(abs(gain))
    phase = np.angle(gain, deg=True)

    results.append((W, L, gain_db, phase))

    print(f"Gain = {gain_db:.3f} dB")
    print(f"Phase = {phase:.2f} degrees")
# ========================================
# 4. 顯示所有實驗結果
# ========================================

print("\n===== MOSFET W 掃描結果 =====")

print("W(um) | L(um) | Gain(dB) | Phase(deg)")
print("-------------------------------------")

for W, L, gain_db, phase in results:

    print(
        f"{W:5} | {L:5} | "
        f"{gain_db:8.3f} | {phase:10.2f}"
    )

print("\n全部模擬完成！")


# ========================================
# 第27課 Part 3：取得 DC 電流與功耗
# ========================================

print("\n===== MOSFET DC 功耗掃描 =====")

VDD = 5.0
RD = 10000.0

# 重新讀取電路，建立專門執行 .op 的版本
dc_editor = SpiceEditor(str(circuit))

# 移除 AC 指令，改用 DC Operating Point
dc_editor.remove_Xinstruction(r"\.AC.*")
dc_editor.add_instruction(".op")

dc_results = []

for W in W_List:

    dc_editor.set_component_parameters(
        "M1",
        w=f"{W}u",
        l=f"{L}u"
    )

    raw_file, log_file = runner.run_now(
        dc_editor,
        run_filename=f"MOS_DC_W{W}_L{L}.net"
    )

    if raw_file is None:
        raise RuntimeError(f"W={W}um 的 DC 模擬失敗")

    dc_raw = RawRead(str(raw_file))

    # .op 沒有時間或頻率軸，直接讀第一個值
    vout_dc = float(
        np.real(
            dc_raw.get_trace("V(vout)").get_wave()[0]
        )
    )

    # 利用電阻壓降計算汲極電流
    id_a = (VDD - vout_dc) / RD

    # 計算電源直流功耗
    power_w = VDD * id_a

    dc_results.append((W, vout_dc, id_a, power_w))

    print(
        f"W={W}um, "
        f"Vout={vout_dc:.3f}V, "
        f"Id={id_a*1000:.4f}mA, "
        f"Power={power_w*1000:.4f}mW"
    )


# ========================================
# 第27課 Part 4：W、L 雙參數搜尋
# ========================================

print("\n===== MOSFET W/L 雙參數搜尋 =====")

W_values = [10, 20, 30, 40]
L_values = [1, 2, 3]

target_gain = 15.0   # dB
max_power = 1.0      # mW

feasible_designs = []

print("W | L | Gain(dB) | Power(mW) | Result")
print("--------------------------------------")

for length in L_values:
    for width in W_values:

        # 1. 修改 AC 電路參數
        editor.set_component_parameters(
            "M1",
            w=f"{width}u",
            l=f"{length}u"
        )

        # 2. 執行 AC Analysis
        ac_file, ac_log = runner.run_now(
            editor,
            run_filename=(
                f"MOS_GRID_AC_W{width}_L{length}.net"
            )
        )

        if ac_file is None or ac_log is None:
            raise RuntimeError("AC 模擬失敗")

        ac_data = RawRead(
            str(Path(ac_log).with_suffix(".raw"))
        )

        freq = np.asarray(
            ac_data.get_trace("frequency").get_wave()
        ).real

        vin_data = np.asarray(
            ac_data.get_trace("V(vin)").get_wave()
        )

        vout_data = np.asarray(
            ac_data.get_trace("V(vout)").get_wave()
        )

        idx = np.argmin(np.abs(freq - 1000))

        gain_value = vout_data[idx] / vin_data[idx]
        gain_db = 20 * np.log10(abs(gain_value))

        # 3. 修改 DC 電路參數
        dc_editor.set_component_parameters(
            "M1",
            w=f"{width}u",
            l=f"{length}u"
        )

        # 4. 執行 DC Operating Point
        dc_file, dc_log = runner.run_now(
            dc_editor,
            run_filename=(
                f"MOS_GRID_DC_W{width}_L{length}.net"
            )
        )

        if dc_file is None:
            raise RuntimeError("DC 模擬失敗")

        dc_data = RawRead(str(dc_file))

        vout_dc = float(np.real(
            dc_data.get_trace("V(vout)").get_wave()[0]
        ))

        # 5. 計算電流與功耗
        id_a = (VDD - vout_dc) / RD
        power_mw = VDD * id_a * 1000

        # 6. 驗證飽和區及設計規格
        saturation_ok = vout_dc >= (1.2 - 0.7)

        success = (
            gain_db >= target_gain
            and power_mw <= max_power
            and saturation_ok
        )

        if success:
            feasible_designs.append(
                (width, length, gain_db, power_mw)
            )

        status = "PASS" if success else "FAIL"

        print(
            f"{width:2} | {length:1} | "
            f"{gain_db:8.3f} | "
            f"{power_mw:9.4f} | {status}"
        )

print("--------------------------------------")
print("搜尋總組數:", len(W_values) * len(L_values))
print("符合規格的組數:", len(feasible_designs))

print("\n符合規格的 MOSFET 設計：")

for width, length, gain_db, power_mw in feasible_designs:
    print(
        f"W={width}um, L={length}um, "
        f"Gain={gain_db:.3f}dB, "
        f"Power={power_mw:.4f}mW"
    )
