"""
MuJoCo 入门 — 创建一个简单的物理场景并仿真。

运行: python 03-simulation/code/mujoco_hello.py
"""

import mujoco
import numpy as np
import matplotlib.pyplot as plt


SCENE_XML = """
<mujoco model="hello_mujoco">
  <option gravity="0 0 -9.81" timestep="0.002"/>
  
  <worldbody>
    <light diffuse=".5 .5 .5" pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba=".9 .9 .9 1"/>
    
    <!-- 红色方块 (自由落体) -->
    <body name="red_box" pos="0 0 2">
      <joint type="free"/>
      <geom type="box" size=".1 .1 .1" rgba="1 0 0 1" mass="1"/>
    </body>
    
    <!-- 蓝色球 (自由落体, 偏移位置) -->
    <body name="blue_ball" pos="0.3 0 1.5">
      <joint type="free"/>
      <geom type="sphere" size=".08" rgba="0 0 1 1" mass="0.5"/>
    </body>
  </worldbody>
</mujoco>
"""


def simulate_and_record(duration=3.0):
    """仿真并记录轨迹"""
    model = mujoco.MjModel.from_xml_string(SCENE_XML)
    data = mujoco.MjData(model)

    dt = model.opt.timestep
    n_steps = int(duration / dt)

    box_positions = []
    ball_positions = []
    times = []

    for i in range(n_steps):
        mujoco.mj_step(model, data)

        box_pos = data.body("red_box").xpos.copy()
        ball_pos = data.body("blue_ball").xpos.copy()
        box_positions.append(box_pos)
        ball_positions.append(ball_pos)
        times.append(i * dt)

    return (
        np.array(times),
        np.array(box_positions),
        np.array(ball_positions),
    )


def plot_trajectories(times, box_pos, ball_pos):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 高度随时间变化
    axes[0].plot(times, box_pos[:, 2], "r-", label="Red Box (z)")
    axes[0].plot(times, ball_pos[:, 2], "b-", label="Blue Ball (z)")
    axes[0].axhline(y=0, color="gray", linestyle="--", alpha=0.5, label="Ground")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Height (m)")
    axes[0].set_title("Height vs Time")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # XZ 平面轨迹
    axes[1].plot(box_pos[:, 0], box_pos[:, 2], "r.-", markersize=1, label="Red Box")
    axes[1].plot(ball_pos[:, 0], ball_pos[:, 2], "b.-", markersize=1, label="Blue Ball")
    axes[1].set_xlabel("X (m)")
    axes[1].set_ylabel("Z (m)")
    axes[1].set_title("Trajectory (XZ plane)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_aspect("equal")

    plt.tight_layout()
    plt.savefig("03-simulation/mujoco_hello.png", dpi=150)
    plt.show()
    print("图表已保存到 03-simulation/mujoco_hello.png")


def render_frame(model, data):
    """渲染单帧（离屏渲染，不需要显示器）"""
    renderer = mujoco.Renderer(model, height=480, width=640)
    mujoco.mj_forward(model, data)
    renderer.update_scene(data)
    pixels = renderer.render()
    renderer.close()

    plt.figure(figsize=(8, 6))
    plt.imshow(pixels)
    plt.axis("off")
    plt.title("MuJoCo Rendered Frame")
    plt.tight_layout()
    plt.savefig("03-simulation/mujoco_frame.png", dpi=150)
    plt.show()
    print("渲染帧已保存到 03-simulation/mujoco_frame.png")


if __name__ == "__main__":
    print("🤖 MuJoCo Hello World\n")
    print(f"MuJoCo version: {mujoco.__version__}")

    print("\n运行仿真 (3秒)...")
    times, box_pos, ball_pos = simulate_and_record(duration=3.0)
    print(f"  记录了 {len(times)} 步")
    print(f"  红色方块最终位置: {box_pos[-1]}")
    print(f"  蓝色球最终位置:   {ball_pos[-1]}")

    plot_trajectories(times, box_pos, ball_pos)

    print("\n渲染初始帧...")
    model = mujoco.MjModel.from_xml_string(SCENE_XML)
    data = mujoco.MjData(model)
    try:
        render_frame(model, data)
    except Exception as e:
        print(f"  渲染失败 (可能缺少 EGL/显示器): {e}")
        print("  这在云服务器上是正常的，请配置 MUJOCO_GL=egl")
