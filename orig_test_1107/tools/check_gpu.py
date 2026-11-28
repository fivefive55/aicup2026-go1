"""在訓練機上先跑這支，確認 PyTorch 真的能用這張顯卡。

    python tools/check_gpu.py

RTX 50 系列（Blackwell，compute capability 12.0）需要 CUDA 12.8 以上編譯的 PyTorch。
baseline 寫的 torch 2.6.0+cu124 在 5080 上會出現「no kernel image is available」。
"""
import importlib
import platform
import shutil
import sys
import time

sys.stdout.reconfigure(errors="replace")
ok = True


def fail(msg):
    global ok
    ok = False
    print("[錯誤]", msg)


print(f"Python {sys.version.split()[0]} · {platform.system()} {platform.release()}")

for name in ("pandas", "numpy", "scipy", "sgfmill"):
    try:
        mod = importlib.import_module(name)
        print(f"  {name:<11} {getattr(mod, '__version__', 'ok')}")
    except ImportError:
        fail(f"缺少套件 {name}：pip install {name}")

try:
    import torch
except ImportError:
    fail("沒有安裝 PyTorch")
    sys.exit(1)

print(f"  torch       {torch.__version__}（CUDA {torch.version.cuda}）")
if not torch.cuda.is_available():
    fail("torch.cuda.is_available() 是 False：裝到 CPU 版 torch，或顯卡驅動沒裝好")
else:
    cap = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    print(f"  GPU         {props.name} · {props.total_memory / 2**30:.1f} GB · sm_{cap[0]}{cap[1]}")
    if f"sm_{cap[0]}{cap[1]}" not in torch.cuda.get_arch_list():
        fail(f"這版 torch 不支援 sm_{cap[0]}{cap[1]}。RTX 50 系列請改裝 CUDA 12.8 以上的版本，例如：\n"
             "        pip install torch --index-url https://download.pytorch.org/whl/cu128")
    else:
        try:
            # 跑一次跟 baseline 同形狀的卷積 forward/backward（bf16），確認 kernel 真的能執行
            net = torch.nn.Sequential(
                torch.nn.Conv2d(17, 128, 3, padding=1), torch.nn.BatchNorm2d(128), torch.nn.ReLU(),
                torch.nn.Conv2d(128, 128, 3, padding=1),
            ).cuda()
            x = torch.randn(300, 17, 19, 19, device="cuda")
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(20):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = net(x).float().mean()
                loss.backward()
            torch.cuda.synchronize()
            print(f"  卷積測試    OK（20 次 forward/backward {time.time() - t:.2f} 秒）")
        except RuntimeError as e:
            fail(f"卷積測試失敗：{e}")

free = shutil.disk_usage(".").free / 2**30
print(f"  目前磁碟剩餘 {free:.0f} GB（玩家辨識特徵約 13 GB，約 100 萬個小檔案）")
if free < 30:
    fail("磁碟空間建議至少保留 30 GB")


print("\n全部通過，可以開始訓練。" if ok else "\n請先修正上面的錯誤。")
sys.exit(0 if ok else 1)
