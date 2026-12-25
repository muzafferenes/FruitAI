import tkinter as tk
import subprocess
import sys
from pathlib import Path

root = tk.Tk()
root.title("FruitAI - Research Demo")
root.geometry("620x530")
root.configure(bg="#111827")
root.resizable(False, False)

base = Path(__file__).resolve().parent
checkpoint = "results/wm_mpc/wm_full1m/best.pt"

def launch(args):
    subprocess.Popen(
        [sys.executable] + args,
        cwd=str(base),
        creationflags=subprocess.CREATE_NEW_CONSOLE
    )

tk.Label(
    root, text="FruitAI",
    font=("Segoe UI", 30, "bold"),
    bg="#111827", fg="#2dd4bf"
).pack(pady=(22, 0))

tk.Label(
    root, text="AI Research & Demonstration Center",
    font=("Segoe UI", 12),
    bg="#111827", fg="#94a3b8"
).pack(pady=(0, 22))

def button(text, args, color):
    tk.Button(
        root, text=text,
        command=lambda: launch(args),
        font=("Segoe UI", 12, "bold"),
        bg=color, fg="white",
        activebackground="#475569",
        activeforeground="white",
        relief="flat", cursor="hand2",
        width=46, height=2
    ).pack(pady=6)

button("DQN - Compare Five Agents",
       ["compare.py"], "#2563eb")

button("MPC - Fixed Horizon",
       ["-m", "worldmodel.live_mpc",
        "--checkpoint", checkpoint,
        "--device", "cuda"], "#7c3aed")

button("AH-MPC - Adaptive Horizon",
       ["-m", "worldmodel.live_ahmpc",
        "--checkpoint", checkpoint,
        "--ah-config", "ah_frozen.json",
        "--scenario", "normal",
        "--seed", "4900000",
        "--device", "cuda",
        "--latency-mode", "measured"], "#059669")

button("Human Player",
       ["play_human.py"], "#b45309")

button("Experimental Results - Dashboard",
       ["-m", "streamlit", "run",
        "dashboard_v3.py"], "#0369a1")

tk.Label(
    root, text="Muzaffer Enes Bulat | Software Engineering",
    bg="#111827", fg="#94a3b8",
    font=("Segoe UI", 10)
).pack(pady=15)

root.mainloop()
