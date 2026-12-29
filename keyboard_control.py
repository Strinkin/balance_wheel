"""Linux X11 键盘速度指令。后台检测点按，控制循环只读取最近的 (v, w)。"""

import ctypes as ct
import math
import os
import threading


def _window_pid(x11, display, window, pid_atom):
    """读取当前窗口的进程号，避免在其他应用中打字时改变速度。"""
    actual_type = ct.c_ulong()
    fmt = ct.c_int()
    count = ct.c_ulong()
    remaining = ct.c_ulong()
    data = ct.POINTER(ct.c_ulong)()
    status = x11.XGetWindowProperty(
        display, window, pid_atom, 0, 1, False, 6,  # XA_CARDINAL
        ct.byref(actual_type), ct.byref(fmt), ct.byref(count),
        ct.byref(remaining), ct.byref(data),
    )
    try:
        if status == 0 and count.value == 1 and fmt.value == 32:
            return data[0]
    finally:
        if data:
            x11.XFree(data)


class KeyboardControl:
    """W/S 调整线速度，A/D 调整角速度，空格清零。松开按键保留指令。"""

    def __init__(self, v_step: float = 0.05, w_step: float = 0.1):
        if not all(math.isfinite(x) and x > 0 for x in (v_step, w_step)):
            raise ValueError("速度步长必须是有限正数")
        self.v_step = v_step
        self.w_step = w_step
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._v_steps = self._w_steps = 0

    def get_command(self) -> tuple[float, float]:
        """一次读取两个目标值，单位分别为 m/s 和 rad/s。"""
        with self._lock:
            return self._v_steps * self.v_step, self._w_steps * self.w_step

    def _apply(self, pressed: set[str]) -> None:
        # 保存整数档位，正反点按相同次数后精确回到零。
        with self._lock:
            if " " in pressed:
                self._v_steps = self._w_steps = 0
            else:
                self._v_steps += ("w" in pressed) - ("s" in pressed)
                self._w_steps += ("a" in pressed) - ("d" in pressed)

    def start(self) -> None:
        if self._thread is not None:
            return
        x11 = ct.CDLL("libX11.so.6")
        x11.XOpenDisplay.restype = ct.c_void_p
        x11.XKeysymToKeycode.restype = ct.c_ubyte
        x11.XInternAtom.restype = ct.c_ulong
        display = ct.c_void_p(x11.XOpenDisplay(None))
        if not display:
            raise RuntimeError("无法连接 X11 显示器，请在图形桌面运行")
        self._stop.clear()
        self._thread = threading.Thread(target=self._listen, args=(x11, display), daemon=True)
        self._thread.start()

    def _listen(self, x11, display) -> None:
        try:
            codes = {key: x11.XKeysymToKeycode(display, ord(key)) for key in "wsad "}
            pid_atom = x11.XInternAtom(display, b"_NET_WM_PID", False)
            window, revert = ct.c_ulong(), ct.c_int()
            keys = (ct.c_ubyte * 32)()
            last_window = None
            focused = False
            previous = None
            while not self._stop.wait(0.005):
                x11.XGetInputFocus(display, ct.byref(window), ct.byref(revert))
                if window.value != last_window:
                    previous = None
                    last_window = window.value
                    focused = (window.value > 1 and
                               _window_pid(x11, display, window, pid_atom) == os.getpid())
                if not focused:
                    continue
                x11.XQueryKeymap(display, keys)
                down = {key for key, code in codes.items()
                        if keys[code // 8] & (1 << (code % 8))}
                # 只处理从松开到按下的变化，长按不会重复加速。
                if previous is not None and down != previous:
                    self._apply(down - previous)
                previous = down
        finally:
            x11.XCloseDisplay(display)

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None
        self._apply({" "})
