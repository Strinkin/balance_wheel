# 前馈控制：能不能在偏差出现之前就把力矩算好？

在 [LQR](LQR_README.md) 和 [SMC](SMC_README.md) 里，控制器都先等实际状态偏离目标，再用反馈把误差拉回来。比如想让车以 0.10 m/s 匀速前进，反馈需要先积累出一点速度误差或位置误差，才会给出持续力矩。**能不能根据目标运动和平衡车模型，提前算出维持这段运动所需的力矩和车身倾角？**

这节学习前馈控制（Feedforward）。它根据目标速度和目标加速度，用动力学模型反算参考俯仰角和所需力矩，再把前馈力矩和 LQR 反馈力矩相加，得到最终的单轮平衡力矩。前馈负责“按计划出力”，反馈负责修正模型误差、摩擦和外部扰动。

## 1. 我要填哪些参数？

在[示例](../example/Feedforward_example.py)中，`controller = FeedforwardController()` 使用下列默认值。也可以像下面这样明确写出参数：

```python
import numpy as np
from algorithm.Feedforward import FeedforwardController

controller = FeedforwardController(
    Q=np.diag([49.0, 1.0, 2.0, 0.0025]),  # 反馈部分沿用 LQR 的状态权重
    R=np.array([[100.0]]),                # 反馈部分的力矩权重
    response_time=0.2,                    # 参考速度响应时间，s
    acceleration_limit=0.25,              # 参考加速度上限，m/s²
)
print("反馈增益 K =", controller.K.round(6))
print(f"参考俯仰角 = {controller.theta_per_acceleration:.6f}×加速度 + "
      f"{controller.theta_per_speed:.6f}×速度")
print(f"前馈力矩 = {controller.torque_per_acceleration:.6f}×加速度 + "
      f"{controller.torque_per_speed:.6f}×速度")
```

```text
反馈增益 K = [-0.7      -0.351342 -0.215524 -0.008736]
参考俯仰角 = 0.291032×加速度 + 0.000000×速度
前馈力矩 = 0.004002×加速度 + 0.044444×速度
```

| 参数 | 谁来设定 | 默认值 | 作用 |
|---|---|---:|---|
| `response_time` | 你设置 | 0.2 s | 参考速度向目标速度靠近的快慢；数值越大，起步和停车越平缓 |
| `acceleration_limit` | 你设置 | 0.25 m/s² | 参考加速度的硬上限，限制参考轨迹的变化速度 |
| `Q`、`R` | 你设置 | 同 LQR | 只用于计算反馈部分的 LQR 增益 `K` |
| `torque_limit` | 类属性 | 0.05 N·m | 每个车轮的力矩上限，前馈与反馈相加后统一限幅 |
| `K` | 程序算出 | 见上 | 反馈增益，直接复用 [LQRController](LQR.py) 的默认权重 |
| `theta_per_acceleration` 等 | 程序算出 | 见上 | 由模型反算出的参考俯仰角和前馈力矩系数 |

这里有两层“参数”：`response_time` 和 `acceleration_limit` 决定**目标怎样变成一条平滑的参考轨迹**；前馈系数则由平衡车模型直接算出，不需要手动填写。反馈部分的 `Q`、`R` 仍然按 LQR 的方式调节即可。

## 2. 前馈和反馈各自做什么？

设实际状态仍然是 $\mathbf X=[x,\ v,\ \theta,\ \omega]^T$，参考轨迹为

$$
\mathbf X_r=[x_r,\ v_r,\ \theta_r,\ 0]^T
$$

其中 $x_r$ 是规划位移，$v_r$ 是参考速度，$\theta_r$ 是参考俯仰角。最终的单轮平衡力矩由两部分相加：

$$
\boxed{u=u_{ff}+u_{fb}=u_{ff}-K(\mathbf X-\mathbf X_r)}
$$

| 部分 | 输入 | 依赖什么 | 负责什么 |
|---|---|---|---|
| 前馈 $u_{ff}$ | 参考速度 $v_r$、参考加速度 $a_r$ | 目标运动 + 动力学模型 | 提前给出维持计划运动所需的力矩 |
| 反馈 $u_{fb}$ | 实际状态与参考状态的误差 | 实际测量 + 反馈增益 `K` | 修正起步偏差、摩擦、接触和外部扰动 |
| 总力矩 $u$ | 两部分相加 | 最后限幅 | 限制在 ±0.05 N·m 内，再交给转向 PI 分配 |

前馈并不能代替反馈。模型是直立附近的小角度线性模型，实际还有关节阻尼、轮地摩擦和碰撞；只靠前馈，任何模型误差都会留下偏差。反过来，只有反馈时，控制器必须等误差出现后才出力；加入前馈后，已知的那部分运动需求被提前算出来，反馈只需要处理剩余误差。

## 3. 先把目标速度变成平滑参考轨迹

键盘每按一次 W，目标速度会直接跳变 0.05 m/s。如果让参考速度也跟着瞬间跳变，前馈就需要一个很大的瞬时加速度。程序用两个参数生成平滑的参考速度：

$$
a_{des}=\frac{v_{target}-v_r}{\text{response\_time}}
$$

$$
a_r=\mathrm{clip}\left(a_{des},\ -a_{max},\ a_{max}\right)
$$

$$
v_r \leftarrow v_r+a_r\Delta t,
\qquad
x_r \leftarrow x_r+v_r\Delta t
$$

`clip` 把数值限制在上下限内。这样目标速度变化后，参考速度不会阶跃，而是按一阶规律接近目标；加速度始终不超过 `acceleration_limit`。代码在每次 `compute()` 开头执行这段更新：

```text
acceleration = (target_speed - self.reference_speed) / self.response_time
self.reference_acceleration = max(-limit, min(limit, acceleration))
self.reference_speed += self.reference_acceleration * dt
self.target_position += self.reference_speed * dt
```

以目标速度从 0 跳到 +0.10 m/s、默认参数 `response_time=0.2 s`、`acceleration_limit=0.25 m/s²` 为例，按 500 Hz 更新参考轨迹，得到：

| 时间 $t$ (s) | 参考速度 $v_r$ (m/s) | 参考加速度 $a_r$ (m/s²) | 参考俯仰角 $\theta_r$ | 前馈力矩 $u_{ff}$ (N·m) |
|---:|---:|---:|---:|---:|
| 0.1 | 0.0255 | 0.2500 | +4.17° | +0.00213 |
| 0.2 | 0.0505 | 0.2500 | +4.17° | +0.00325 |
| 0.3 | 0.0701 | 0.1513 | +2.52° | +0.00372 |
| 0.4 | 0.0819 | 0.0915 | +1.53° | +0.00401 |
| 0.6 | 0.0934 | 0.0335 | +0.56° | +0.00428 |
| 1.0 | 0.0991 | 0.0045 | +0.07° | +0.00442 |

开始时目标与参考相差 0.10 m/s，一阶项需要 0.50 m/s²，被上限截成 0.25 m/s²，参考速度每 0.1 s 增加约 0.025 m/s；当 $v_r$ 超过约 0.05 m/s 后，一阶项小于上限，加速度开始按指数规律减小，参考俯仰角也逐渐回到零。

注意这里的 `target_position` 是**参考速度的积分**，不是原始目标速度的积分。按下空格后，参考速度会平滑降到零，目标位移也会继续前移一段制动距离；也就是说，参考轨迹提前把停车过程规划进去了。这与 LQR 示例中“目标位移直接对目标速度积分”的做法不同，终端里的“位移误差”含义仍是实际位移减规划位移。

## 4. 用模型反算参考俯仰角和前馈力矩

假设参考轨迹以恒定加速度 $a_r$ 前进（参考俯仰角速度取零），把参考状态 $\mathbf X_r=[x_r,\ v_r,\ \theta_r,\ 0]^T$ 和 $u_{ff}$ 代入[四状态模型](model.py) $\dot{\mathbf X}=A\mathbf X+Bu$。只看前进速度和俯仰角速度两行：

$$
a_r=A_{vv}v_r+A_{v\theta}\theta_r+B_vu_{ff}
$$

$$
0=A_{\omega v}v_r+A_{\omega\theta}\theta_r+B_\omega u_{ff}
$$

把已知量移到右边，得到关于 $\theta_r$ 和 $u_{ff}$ 的二元一次方程组：

$$
\begin{bmatrix}
A_{v\theta} & B_v\\
A_{\omega\theta} & B_\omega
\end{bmatrix}
\begin{bmatrix}
\theta_r\\
u_{ff}
\end{bmatrix}
=
\begin{bmatrix}
a_r-A_{vv}v_r\\
-A_{\omega v}v_r
\end{bmatrix}
$$

代入 `linear_model()` 的数值：

$$
\begin{bmatrix}
2.735175 & 50.962595\\
123.347296 & -8968.898157
\end{bmatrix}
\begin{bmatrix}
\theta_r\\
u_{ff}
\end{bmatrix}
=
\begin{bmatrix}
a_r+2.265004\,v_r\\
-398.617696\,v_r
\end{bmatrix}
$$

程序在初始化时求这个 $2\times2$ 矩阵的逆并保存，运行时只需乘一次：

```text
needed = np.array([
    self.reference_acceleration - self.A[1, 1] * self.reference_speed,
    -self.A[3, 1] * self.reference_speed,
])
pitch_reference, feedforward = self._inverse_model @ needed
```

解得

$$
\theta_r\approx0.291032\,a_r
$$

$$
u_{ff}\approx0.004002\,a_r+0.044444\,v_r
$$

第一式里速度项恰好抵消，所以本模型的参考俯仰角基本只由加速度决定：匀速前进时车身目标仍然是直立；加速时需要前倾，减速时需要后倾。第二式中 $0.044444v_r$ 用来抵消模型里的阻尼项，$0.004002a_r$ 是加速度带来的额外需求。

| 参考速度 $v_r$ (m/s) | 参考加速度 $a_r$ (m/s²) | 参考俯仰角 $\theta_r$ | 前馈力矩 $u_{ff}$ (N·m) |
|---:|---:|---:|---:|
| 0.10 | 0.00 | 0.00° | +0.004444 |
| 0.10 | +0.25 | +4.17° | +0.005445 |
| 0.10 | −0.25 | −4.17° | +0.003443 |
| 0.05 | +0.25 | +4.17° | +0.003223 |

前馈力矩和俯仰角是针对“缓慢变化的参考运动”反算的：代码把参考俯仰角速度近似为零，也没有预测未来多步。变化越快，这个近似误差越大，剩余部分交给 LQR 反馈处理。

## 5. 反馈部分怎样修正误差？

有了参考轨迹后，反馈误差定义为实际状态减参考状态：

| 状态误差 | 计算方式 |
|---|---|
| 位移误差 | `position - target_position` |
| 速度误差 | `speed - reference_speed` |
| 俯仰角误差 | `pitch - reference_pitch` |
| 俯仰角速度误差 | `pitch_rate`（参考俯仰角速度近似为零） |

反馈增益直接复用 [LQR](LQR.py) 的默认结果 `K = [-0.700000, -0.351342, -0.215524, -0.008736]`，前馈与反馈相加：

$$
u=u_{ff}-K\mathbf e
$$

最终仍然限制在 ±0.05 N·m 内：

```text
error = np.array([
    self.position - self.target_position,
    speed - self.reference_speed,
    pitch - self.reference_pitch,
    pitch_rate,
])
torque = float(feedforward) - float(self.K @ error)
return max(-self.torque_limit, min(self.torque_limit, torque))
```

理想情况下，如果参考轨迹严格满足模型、没有摩擦和外部扰动，那么把 $\mathbf X=\mathbf X_r$ 代入时误差为零，前馈力矩本身就足以维持参考运动。实际仿真中存在模型误差和扰动，反馈项负责把实际状态拉回参考轨迹。`Q`、`R` 仍然只影响反馈部分，前馈系数由模型决定，不随 `Q`、`R` 改变。

## 6. 手算一次前馈加反馈

假设车辆正在以参考速度 $v_r=0.10$ m/s 匀速前进，$a_r=0$，位移误差和速度误差均为零；此刻实际俯仰角为 +0.02 rad，正在以 −0.10 rad/s 回正。求这一帧的单轮平衡力矩。

先算前馈项：匀速时 $a_r=0$，参考俯仰角为零，前馈只需补偿阻尼：

$$
u_{ff}=0.044444\times0.10+0.004002\times0=+0.004444\ \mathrm{N\cdot m}
$$

再算反馈项，只有俯仰角和俯仰角速度有误差：

| 项目 | 误差 | 增益 `K` | 对反馈力矩的贡献（含公式前的负号） |
|---|---:|---:|---:|
| 俯仰角 | +0.02 rad | −0.215524 | +0.00431048 N·m |
| 俯仰角速度 | −0.10 rad/s | −0.008736 | −0.00087363 N·m |
| 反馈合计 | | | **+0.00343685 N·m** |

两项相加：

$$
u=u_{ff}+u_{fb}=0.004444+0.003437=+0.007881\ \mathrm{N\cdot m}
$$

```python
from algorithm.Feedforward import FeedforwardController

controller = FeedforwardController()
controller.reference_speed = 0.10   # 手动放入匀速参考状态，便于核对两项
u = controller.compute(target_speed=0.10, speed=0.10, pitch=0.02, pitch_rate=-0.10, dt=0)
print(round(u, 6))
```

```text
0.007881
```

如果没有前馈项，单靠反馈只有 +0.003437 N·m；加入前馈后，为了维持 0.10 m/s 巡航额外补上了 +0.004444 N·m。两项都不超过 ±0.05 N·m，因此没有被限幅截断。

## 7. 在代码里找到每一步

| 步骤 | 代码 | 作用 |
|---|---|---|
| 建立模型 | `self.A, self.B = linear_model()` | 复用平衡车四状态线性模型 |
| 求逆模型矩阵 | `matrix = np.array([[A[1,2], B[1,0]], [A[3,2], B[3,0]]])` | 准备反算参考俯仰角和前馈力矩 |
| 反馈增益 | `self.feedback = LQRController(Q=Q, R=R)` | 复用 LQR 权重和反馈增益 `K` |
| 重置 | `controller.reset()` | 清空实际位移、规划位移和参考轨迹状态 |
| 更新实际位移 | `self.position += speed * dt` | 对前进速度积分 |
| 生成参考轨迹 | 一阶趋近 + 加速度限幅，更新 `reference_speed`、`target_position` | 把目标速度变成平滑参考速度与规划位移 |
| 反算前馈 | `pitch_reference, feedforward = self._inverse_model @ needed` | 由参考速度和加速度得到参考俯仰角和前馈力矩 |
| 叠加反馈 | `torque = float(feedforward) - float(self.K @ error)` | LQR 反馈修正实际状态与参考的偏差 |
| 限幅与分配 | `steering.wheel_torques(torque, ...)` | 平衡力矩限幅至 ±0.05 N·m，再叠加转向差动 |
| 下发指令 | `env.step([MITCommand(tau_ff=left), MITCommand(tau_ff=right)])` | 500 Hz 控制循环，仿真后台 2000 Hz 推进 |

## 8. 运行示例和调参

使用装有 `numpy`、`scipy` 和 `mujoco` 的 Python 3.10+ 环境，在项目根目录运行：

```bash
python example/Feedforward_example.py
# 无窗口静止平衡测试
python example/Feedforward_example.py --headless --duration 5
```

选中 MuJoCo 窗口后，[键盘模块](../keyboard_control.py) 使用 Linux X11 接管下列按键：

| 按键 | 每次点按的作用 |
|---|---|
| W / S | 目标前进速度增加 / 减少 0.05 m/s |
| A / D | 目标转向角速度增加 / 减少 0.10 rad/s，正值左转 |
| 空格 | 两个目标速度清零 |

终端约每秒打印 10 次，除了目标速度、实际速度、角速度、位移误差、俯仰角和左右力矩外，还会打印**参考速度**以及**参考俯仰角/实际俯仰角**，可以直接观察前馈规划的运动和实际跟踪情况。按下 W 后，参考速度会在一小段时间内逐渐上升，参考俯仰角先前倾再回到零；按下空格后，参考速度平滑下降并把制动距离算进规划位移。

调参时先只改一个参数：

- `response_time` 越大，参考速度变化越慢，起步和停车更柔和，峰值倾角通常越小，但跟随目标速度也更慢；越小则更接近直接阶跃指令。
- `acceleration_limit` 限制参考加速度。减小它会压低起步和制动时的峰值倾角和峰值力矩，但加速和停车所需距离变长；增大它会更快响应，也可能需要更大力矩。
- `Q`、`R` 只影响反馈部分，调法与前馈无关，可以和 [LQR](LQR_README.md) 的调参方式对照。
- 前馈系数由模型参数决定，不要手动改它们；如果真的更换了车身质量、轮径或电机参数，应更新 `model.linear_model()` 中的模型参数，让前馈和反馈一起变化。

## 9. 固定步长对比实验

沿用前面几节的固定步长测试：物理步长 0.5 ms，每 4 步更新一次控制（500 Hz）；前 2 秒保持静止，第 2 到 5 秒目标速度为 +0.10 m/s，随后清零；第 7 到 7.1 秒沿世界 X 正方向对车身施加 0.1 N 外力。全程 10.5 秒。停车误差取第 6.5 到 7 秒位移误差绝对值的平均值，其余列取对应时段的绝对峰值或平均速度。

| 控制器 | 4～5 秒平均速度 (m/s) | 2～5 秒最大绝对倾角 | 7～8 秒最大绝对倾角 | 峰值单轮平衡力矩 (N·m) | 6.5～7 秒平均绝对位移误差 (mm) |
|---|---:|---:|---:|---:|---:|
| [LQR](LQR_README.md) | 0.0988 | 10.19° | 4.21° | 0.0413 | 3.82 |
| [LQI](LQI_README.md) | 0.0999 | 11.20° | 6.45° | 0.0493 | 1.83 |
| [SMC](SMC_README.md) | 0.1014 | 8.73° | 3.45° | 0.0292 | 3.84 |
| [MPC](MPC_README.md) | 0.1016 | 9.78° | 4.01° | 0.0343 | 3.90 |
| 前馈 + LQR（默认） | 0.1007 | 6.30° | 3.15° | 0.0198 | 7.41 |

这次测试里，前馈控制器把峰值倾角从 LQR 的 10.19° 降到 6.30°，峰值力矩从 0.0413 N·m 降到 0.0198 N·m，说明匀速补偿和参考轨迹平滑确实让出力更省、姿态更平稳。它的停车偏差比 LQR 大，原因之一是平滑参考轨迹改变了停车阶段的相位，另外前馈只补偿模型中的已知阻尼，实际关节摩擦和轮地接触造成的剩余偏差仍由反馈慢慢处理。前馈改善了运动过程的平顺性，但并没有像 LQI 那样专门消除停车后的稳态位置偏差。

## 10. 改前馈参数会怎样？

继续使用上面的固定步长测试，只改变 `response_time` 或 `acceleration_limit`，其余保持默认：

| 只改变一项 | 2～5 秒最大绝对倾角 | 峰值单轮平衡力矩 (N·m) | 6.5～7 秒平均绝对位移误差 (mm) |
|---|---:|---:|---:|
| 默认值（`response_time=0.2`，`acceleration_limit=0.25`） | 6.30° | 0.0198 | 7.41 |
| `response_time` 0.2 → 0.05 | 6.87° | 0.0199 | 4.32 |
| `response_time` 0.2 → 0.1 | 6.87° | 0.0207 | 7.33 |
| `response_time` 0.2 → 0.3 | 5.60° | 0.0212 | 9.99 |
| `acceleration_limit` 0.25 → 0.15 | 5.07° | 0.0147 | 7.23 |
| `acceleration_limit` 0.25 → 0.4 | 7.89° | 0.0306 | 7.26 |

减小 `acceleration_limit` 后，前馈参考俯仰角变小，峰值倾角和峰值力矩都下降；增大 `acceleration_limit` 则相反。加长 `response_time` 会让参考速度变化更慢，本组测试中峰值倾角下降，但停车偏差有所增加。和所有固定步长测试一样，这些数值会受摩擦和接触相位影响，调参时应在终端里同时观察参考速度、实际速度、参考角与实际角。

## 11. 和已有纵向控制器对照

| 算法 | 手动设置 | 程序计算 | 运行时怎样出力 |
|---|---|---|---|
| [LQR](LQR_README.md) | 状态权重 `Q`、力矩权重 `R` | 4 个反馈增益 `K` | 按四项误差加权反馈，再限幅 |
| [LQI](LQI_README.md) | 额外设置位移积分权重 | 5 个反馈增益 `K` | 把位移误差积分也纳入反馈 |
| [SMC](SMC_README.md) | 三个面上极点、`eta`、`phi` | 滑模面系数 `C` | 等效力矩加边界层切换力矩 |
| [MPC](MPC_README.md) | `Q`、`R`、预测步数、采样周期 | 终端代价 `P`、等效增益 `K`、预测矩阵 | 预测未来多步，带力矩上下限求解二次规划，只执行第一步 |
| 前馈 + 反馈 | 参考响应时间、加速度上限、反馈权重 `Q`、`R` | 前馈系数和反馈增益 `K` | 先平滑目标轨迹，由模型反算前馈力矩，再叠加反馈修正 |

前馈控制适合处理**已知且可预测的运动需求**：目标速度、加速度以及模型里确定的阻尼项都可以提前算出；反馈控制适合处理**未知和未建模的部分**：初始误差、摩擦、接触、外部扰动。它也依赖模型准确性，本例只在线性小角度模型上反算准静态参考，参考加速度变化很快或角度较大时前馈会偏离实际，需要反馈兜底。若还希望消除停车后的位置偏差，可以继续结合 LQI 或 MPC 的约束规划。
