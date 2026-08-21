# -*- coding: utf-8 -*-
"""tkinter 图形界面 + 对局控制器：调度人类点击与 AI 思考（AI 在后台线程计算）。"""

import threading
import tkinter as tk
from tkinter import messagebox, font as tkfont

from .game import Game, EMPTY, BLACK, WHITE

CELL, MARGIN, STONE_R = 34, 40, 14


class Connect6GUI:
    def __init__(self, root, game, black, white, delay=400):
        self.root, self.game, self.delay = root, game, delay
        self.players = {BLACK: black, WHITE: white}
        self.last = None
        self.busy = False      # AI 思考/落子进行中
        self.gen = 0           # 对局代数（重开对局时作废旧 AI 线程）

        root.title(f"Connect6 六子棋  黑 [{black.name}] vs 白 [{white.name}]")
        px = MARGIN * 2 + CELL * (game.size - 1)

        top = tk.Frame(root)
        top.pack(pady=6)
        tk.Button(top, text="重新开始", command=self.restart).pack()

        self.status = tk.Label(root, text="", font=tkfont.Font(size=13, weight="bold"))
        self.status.pack(pady=2)

        self.canvas = tk.Canvas(root, width=px, height=px, bg="#dcb35c",
                                highlightthickness=0)
        self.canvas.pack(padx=10, pady=10)
        self.canvas.bind("<Button-1>", self.on_click)

        self.redraw()
        self.root.after(300, self.next_turn)

    def cur(self):
        return self.players[self.game.player]

    # ---------- 绘制 ----------
    def gx(self, i):
        return MARGIN + i * CELL

    def redraw(self):
        c, g, n = self.canvas, self.game.grid, self.game.size
        c.delete("all")
        for i in range(n):
            c.create_line(self.gx(0), self.gx(i), self.gx(n - 1), self.gx(i))
            c.create_line(self.gx(i), self.gx(0), self.gx(i), self.gx(n - 1))
        for x in range(n):
            for y in range(n):
                if g[x][y] != EMPTY:
                    cx, cy = self.gx(y), self.gx(x)
                    c.create_oval(cx - STONE_R, cy - STONE_R,
                                  cx + STONE_R, cy + STONE_R,
                                  fill="black" if g[x][y] == BLACK else "white",
                                  outline="#333" if g[x][y] == BLACK else "#999")
        if self.last:
            x, y = self.last
            c.create_oval(self.gx(y) - 4, self.gx(x) - 4,
                          self.gx(y) + 4, self.gx(x) + 4,
                          outline="red" if g[x][y] == WHITE else "yellow", width=2)
        if self.game.win_cells:
            pts = []
            for (x, y) in self.game.win_cells:
                pts += [self.gx(y), self.gx(x)]
            c.create_line(*pts, fill="red", width=3, dash=(6, 4))

    def update_status(self, extra=""):
        g = self.game
        if g.over:
            return
        side = "黑方" if g.player == BLACK else "白方"
        self.status.config(
            text=f"{side}({self.cur().name}) 落子，本回合还需 {g.stones_left} 子 {extra}",
            fg="black" if g.player == BLACK else "#555")

    # ---------- 交互 ----------
    def on_click(self, event):
        g = self.game
        if g.over or self.busy or not self.cur().human:
            return
        j = round((event.x - MARGIN) / CELL)
        i = round((event.y - MARGIN) / CELL)
        if not g.in_bounds(i, j) or g.grid[i][j] != EMPTY:
            return
        self.place(i, j)
        if not g.over:
            self.next_turn()          # ★修复：每子后都调用

    def place(self, x, y):
        self.game.apply(x, y)
        self.last = (x, y)
        self.redraw()
        if self.game.over:
            self.show_result()
        else:
            self.update_status()

    def show_result(self):
        g = self.game
        if g.winner is None:
            msg = "棋盘下满，平局！"
        else:
            p = self.players[g.winner]
            msg = f"🎉 {p.name}（{'黑' if g.winner == BLACK else '白'}）连成六子获胜！"
        self.status.config(text=msg, fg="red")
        self.root.after(300, lambda: messagebox.showinfo("游戏结束", msg))

    # ---------- 回合调度 ----------
    def next_turn(self):
        if self.game.over:
            return
        if self.cur().human:
            self.update_status()
        else:
            self.start_ai()

    def start_ai(self):
        if self.busy or self.game.over:
            return
        self.busy = True
        self.update_status("（AI 思考中…）")
        game, color, n = self.game, self.game.player, self.game.stones_left
        player, gen = self.cur(), self.gen

        def work():
            try:
                moves, err = player.get_moves(game, color, n), None
            except Exception as e:     # noqa
                moves, err = None, e
            self.root.after(0, lambda: self.ai_ready(moves, err, gen))

        threading.Thread(target=work, daemon=True).start()

    def ai_ready(self, moves, err, gen):
        self.busy = False
        if gen != self.gen:            # 对局已被重开，丢弃结果
            return
        if err is not None:
            messagebox.showerror("AI 出错", repr(err))
            return

        def step(i):
            if self.game.over or gen != self.gen:
                return
            if i >= len(moves):
                self.next_turn()
                return
            x, y = moves[i]
            if self.game.grid[x][y] == EMPTY:
                self.place(x, y)
            self.root.after(self.delay, lambda: step(i + 1))

        step(0)

    def restart(self):
        self.gen += 1
        self.busy = False
        self.game = Game(self.game.size)
        self.last = None
        self.redraw()
        self.next_turn()


def run_gui(game, black, white, delay=400):
    root = tk.Tk()
    Connect6GUI(root, game, black, white, delay)
    root.mainloop()
