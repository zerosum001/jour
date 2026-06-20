import pyvisa
import csv
import os
from datetime import datetime

def acquire_spectrum():
    print("=" * 60)
    print("MS9740A 光谱采集程序")
    print("=" * 60)

    # 初始化
    rm = pyvisa.ResourceManager()
    print("正在连接光谱仪...")

    try:
        instrument = rm.open_resource('TCPIP0::192.168.0.10::INSTR')
        instrument.timeout = 30000

        # 验证连接
        idn = instrument.query('*IDN?')
        print(f"连接成功: {idn.strip()}")

        # 设置参数
        print("\n设置测量参数...")
        instrument.write('RES 0.03')  # 分辨率 0.03nm
        instrument.write('WSS 1545,1565')  # 波长范围 1545-1565nm
        print("  分辨率: 0.03 nm")
        print("  波长范围: 1545-1565 nm")

        # 扫描
        print("\n开始扫描...")
        instrument.write('SSI')
        instrument.query('*OPC?')
        print("扫描完成!")

        # 获取数据
        print("获取数据...")
        dca_data = instrument.query('DCA?')
        start_wl, stop_wl, points = dca_data.strip().split(',')
        start_wl = float(start_wl)
        stop_wl = float(stop_wl)
        points = int(points)

        wavelength_step = (stop_wl - start_wl) / (points - 1) if points > 1 else 0
        print(f"  起始波长: {start_wl} nm")
        print(f"  终止波长: {stop_wl} nm")
        print(f"  采样点数: {points}")
        print(f"  波长步长: {wavelength_step:.6f} nm")

        intensity_data = instrument.query('DMA?')
        intensity_values = [float(v) for v in intensity_data.strip().split('\n') if v.strip()]

        wavelengths = [start_wl + i * wavelength_step for i in range(points)]

        # 保存数据
        output_dir = 'e:/claude/jour/caiji'
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(output_dir, f'spectrum_{timestamp}.csv')

        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Wavelength (nm)', 'Intensity (dBm)'])
            for wl, inten in zip(wavelengths[:len(intensity_values)], intensity_values):
                writer.writerow([wl, inten])

        print(f"\n数据已保存: {filename}")
        print(f"数据点数: {min(len(wavelengths), len(intensity_values))}")

    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            instrument.close()
        except:
            pass
        print("\n程序结束")

if __name__ == "__main__":
    acquire_spectrum()
