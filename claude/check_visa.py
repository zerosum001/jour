import pyvisa
import socket

def check_environment():
    print("=" * 60)
    print("环境检查")
    print("=" * 60)

    # 1. 检查 pyvisa 安装
    print("\n1. 检查 pyvisa:")
    try:
        import pyvisa
        print(f"   pyvisa 版本: {pyvisa.__version__}")
    except ImportError:
        print("   [错误] pyvisa 未安装")
        print("   运行: pip install pyvisa")
        return

    # 2. 检查 VISA 后端
    print("\n2. 检查 VISA 后端:")
    try:
        rm = pyvisa.ResourceManager()
        print(f"   VISA 后端: {rm.visalib}")
    except Exception as e:
        print(f"   [错误] VISA 后端问题: {e}")
        print("   可能需要安装 NI-VISA 或 pyvisa-py")
        return

    # 3. 列出可用资源
    print("\n3. 可用 VISA 资源:")
    try:
        resources = rm.list_resources()
        if resources:
            for r in resources:
                print(f"   - {r}")
        else:
            print("   未找到任何资源")
    except Exception as e:
        print(f"   [错误] {e}")

    # 4. 检查网络连接
    print("\n4. 检查网络连接 (192.168.0.10):")
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(3)
        result = sock.connect_ex(('192.168.0.10', 80))
        sock.close()
        if result == 0:
            print("   网络连接正常")
        else:
            print(f"   [错误] 无法连接到 192.168.0.10:80")
            print("   请检查:")
            print("   - 光谱仪是否开机")
            print("   - 网线是否连接")
            print("   - IP 地址是否正确")
    except Exception as e:
        print(f"   [错误] {e}")

    # 5. 尝试连接仪器
    print("\n5. 尝试连接光谱仪:")
    try:
        instrument = rm.open_resource('TCPIP0::192.168.0.10::INSTR')
        instrument.timeout = 5000
        idn = instrument.query('*IDN?')
        print(f"   连接成功!")
        print(f"   设备信息: {idn.strip()}")
        instrument.close()
    except Exception as e:
        print(f"   [错误] 连接失败: {e}")

if __name__ == "__main__":
    check_environment()
