# -*- coding: utf-8 -*-
"""
Interface gráfica com CustomTkinter para o
Sistema Fuzzy Tipo-2 de Qualidade de Vinho Tinto
"""

import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox
import numpy as np
import threading
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.gridspec as gridspec

# Importa as funções do sistema fuzzy existente
from vinhos import (
    criar_sistema,
    inferencia_intervalar_tipo2,
    classificar,
)

# ─── Tema base ────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ─── Paleta de cores personalizada ────────────────────────────
CORES = {
    "bg":          "#0f0f1a",
    "card":        "#1a1a2e",
    "card2":       "#16213e",
    "accent":      "#7c3aed",
    "accent2":     "#a855f7",
    "accent3":     "#c084fc",
    "border":      "#2d2d4e",
    "text":        "#e2e8f0",
    "text_sub":    "#94a3b8",
    "pobre":       "#ef4444",
    "aceitavel":   "#f59e0b",
    "excelente":   "#10b981",
    "slider_bg":   "#1e1e3f",
}

FONTE_TITULO  = ("Inter", 22, "bold")
FONTE_LABEL   = ("Inter", 12, "bold")
FONTE_SUBLABEL= ("Inter", 10)
FONTE_VALOR   = ("Inter", 14, "bold")
FONTE_RESULT  = ("Inter", 28, "bold")
FONTE_SMALL   = ("Inter", 10, "bold")


# ══════════════════════════════════════════════════════════════
class SliderCard(ctk.CTkFrame):
    """Card que agrupa label, slider e entry para um parâmetro."""

    def __init__(self, master, label, unidade, min_val, max_val,
                 default, step=0.01, icone="", **kwargs):
        super().__init__(master,
                         fg_color=CORES["card"],
                         corner_radius=16,
                         border_width=1,
                         border_color=CORES["border"],
                         **kwargs)

        self.min_val = min_val
        self.max_val = max_val
        self._updating = False

        # ── Título do card ──────────────────────────────────
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=18, pady=(14, 4))

        ctk.CTkLabel(header, text=icone + "  " + label,
                     font=FONTE_LABEL,
                     text_color=CORES["accent3"]).pack(side="left")

        self.lbl_val = ctk.CTkLabel(header, text=f"{default:.2f} {unidade}",
                                     font=FONTE_VALOR,
                                     text_color=CORES["text"])
        self.lbl_val.pack(side="right")

        # ── Slider ──────────────────────────────────────────
        self.var = ctk.DoubleVar(value=default)
        self.slider = ctk.CTkSlider(self,
                                    from_=min_val, to=max_val,
                                    variable=self.var,
                                    number_of_steps=int((max_val - min_val) / step),
                                    button_color=CORES["accent"],
                                    button_hover_color=CORES["accent2"],
                                    progress_color=CORES["accent"],
                                    fg_color=CORES["slider_bg"])
        self.slider.pack(fill="x", padx=18, pady=(0, 4))
        self.slider.configure(command=self._on_slider)

        # ── Entry numérico ───────────────────────────────────
        entry_frame = ctk.CTkFrame(self, fg_color="transparent")
        entry_frame.pack(fill="x", padx=18, pady=(0, 14))

        ctk.CTkLabel(entry_frame, text=f"Min: {min_val}",
                     font=FONTE_SUBLABEL,
                     text_color=CORES["text_sub"]).pack(side="left")
        ctk.CTkLabel(entry_frame, text=f"Max: {max_val}",
                     font=FONTE_SUBLABEL,
                     text_color=CORES["text_sub"]).pack(side="right")

        self.entry_var = tk.StringVar(value=f"{default:.2f}")
        self.entry = ctk.CTkEntry(entry_frame,
                                   textvariable=self.entry_var,
                                   width=80,
                                   justify="center",
                                   font=FONTE_SMALL,
                                   fg_color=CORES["card2"],
                                   border_color=CORES["accent"],
                                   text_color=CORES["text"])
        self.entry.pack()
        self.entry_var.trace_add("write", self._on_entry)

    def _on_slider(self, val):
        if self._updating:
            return
        self._updating = True
        v = round(float(val), 2)
        self.lbl_val.configure(text=f"{v:.2f}")
        self.entry_var.set(f"{v:.2f}")
        self._updating = False

    def _on_entry(self, *_):
        if self._updating:
            return
        try:
            v = float(self.entry_var.get())
            v = max(self.min_val, min(self.max_val, v))
            self._updating = True
            self.var.set(v)
            self.lbl_val.configure(text=f"{v:.2f}")
            self._updating = False
        except ValueError:
            pass

    def get(self):
        return float(self.var.get())


# ══════════════════════════════════════════════════════════════
class ResultCard(ctk.CTkFrame):
    """Card para exibir um par label/valor de resultado."""

    def __init__(self, master, label, **kwargs):
        super().__init__(master,
                         fg_color=CORES["card2"],
                         corner_radius=12,
                         border_width=1,
                         border_color=CORES["border"],
                         **kwargs)
        ctk.CTkLabel(self, text=label,
                     font=FONTE_SUBLABEL,
                     text_color=CORES["text_sub"]).pack(pady=(10, 2))
        self.lbl = ctk.CTkLabel(self, text="—",
                                 font=("Inter", 15, "bold"),
                                 text_color=CORES["text"])
        self.lbl.pack(pady=(0, 10))

    def set(self, text, color=None):
        self.lbl.configure(text=text,
                            text_color=color or CORES["text"])


# ══════════════════════════════════════════════════════════════
class App(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("Sistema Fuzzy Tipo-2 — Qualidade de Vinho Tinto 🍷")
        self.geometry("1100x760")
        self.minsize(950, 700)
        self.configure(fg_color=CORES["bg"])

        self._build_ui()

    # ── Construção da UI ──────────────────────────────────────
    def _build_ui(self):
        # ─ Header ────────────────────────────────────────────
        header = ctk.CTkFrame(self, fg_color=CORES["card"], corner_radius=0)
        header.pack(fill="x")

        ctk.CTkLabel(header,
                     text="🍷  Sistema Fuzzy Tipo-2 — Qualidade de Vinho Tinto",
                     font=FONTE_TITULO,
                     text_color=CORES["text"]).pack(side="left", padx=24, pady=14)

        ctk.CTkLabel(header,
                     text="Inferência Intervalar Tipo-2 Aproximada",
                     font=FONTE_SUBLABEL,
                     text_color=CORES["text_sub"]).pack(side="right", padx=24)

        # ─ Corpo principal ────────────────────────────────────
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=20, pady=16)
        body.columnconfigure(0, weight=2)
        body.columnconfigure(1, weight=3)
        body.rowconfigure(0, weight=1)

        # ─ Coluna esquerda  (entrada + resultados) ────────────
        left = ctk.CTkFrame(body, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        self._build_inputs(left)
        self._build_results(left)
        self._build_buttons(left)

        # ─ Coluna direita  (gráfico de pertinência) ───────────
        right = ctk.CTkFrame(body,
                              fg_color=CORES["card"],
                              corner_radius=16,
                              border_width=1,
                              border_color=CORES["border"])
        right.grid(row=0, column=1, sticky="nsew")

        self._build_chart(right)

    # ── Sliders de entrada ────────────────────────────────────
    def _build_inputs(self, parent):
        ctk.CTkLabel(parent, text="Parâmetros de Entrada",
                     font=("Inter", 13, "bold"),
                     text_color=CORES["accent3"]).pack(anchor="w", pady=(0, 8))

        self.slider_alcool = SliderCard(parent,
            label="Teor de Álcool", unidade="%",
            min_val=8.0, max_val=15.0, default=11.5, step=0.1,
            icone="🍾")
        self.slider_alcool.pack(fill="x", pady=4)

        self.slider_acidez = SliderCard(parent,
            label="Acidez Volátil", unidade="g/dm³",
            min_val=0.1, max_val=1.6, default=0.5, step=0.01,
            icone="🧪")
        self.slider_acidez.pack(fill="x", pady=4)

        self.slider_sulfatos = SliderCard(parent,
            label="Sulfatos", unidade="g/dm³",
            min_val=0.3, max_val=2.0, default=0.75, step=0.01,
            icone="⚗️")
        self.slider_sulfatos.pack(fill="x", pady=4)

    # ── Cards de resultado ────────────────────────────────────
    def _build_results(self, parent):
        ctk.CTkLabel(parent, text="Resultados",
                     font=("Inter", 13, "bold"),
                     text_color=CORES["accent3"]).pack(anchor="w", pady=(16, 8))

        # ─ Classificação principal ───────────────────────────
        self.frame_class = ctk.CTkFrame(parent,
                                         fg_color=CORES["card"],
                                         corner_radius=16,
                                         border_width=1,
                                         border_color=CORES["border"])
        self.frame_class.pack(fill="x", pady=(0, 8))

        ctk.CTkLabel(self.frame_class, text="Classificação",
                     font=FONTE_SUBLABEL,
                     text_color=CORES["text_sub"]).pack(pady=(12, 0))

        self.lbl_class = ctk.CTkLabel(self.frame_class, text="—",
                                       font=FONTE_RESULT,
                                       text_color=CORES["text"])
        self.lbl_class.pack(pady=(2, 4))

        self.lbl_medio = ctk.CTkLabel(self.frame_class, text="Valor representativo: —",
                                       font=FONTE_SUBLABEL,
                                       text_color=CORES["text_sub"])
        self.lbl_medio.pack(pady=(0, 12))

        # ─ Grade de métricas ─────────────────────────────────
        grid = ctk.CTkFrame(parent, fg_color="transparent")
        grid.pack(fill="x")
        grid.columnconfigure((0, 1, 2), weight=1)

        self.card_lower    = ResultCard(grid, "Lower (conserv.)")
        self.card_lower.grid(row=0, column=0, padx=3, sticky="ew")

        self.card_upper    = ResultCard(grid, "Upper (permiss.)")
        self.card_upper.grid(row=0, column=1, padx=3, sticky="ew")

        self.card_interval = ResultCard(grid, "Intervalo Tipo-2")
        self.card_interval.grid(row=0, column=2, padx=3, sticky="ew")

    # ── Botões ────────────────────────────────────────────────
    def _build_buttons(self, parent):
        btn_frame = ctk.CTkFrame(parent, fg_color="transparent")
        btn_frame.pack(fill="x", pady=(14, 0))
        btn_frame.columnconfigure((0, 1), weight=1)

        self.btn_calc = ctk.CTkButton(btn_frame,
                                       text="🔍  Calcular Qualidade",
                                       font=("Inter", 13, "bold"),
                                       height=44,
                                       corner_radius=12,
                                       fg_color=CORES["accent"],
                                       hover_color=CORES["accent2"],
                                       command=self._calcular)
        self.btn_calc.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        btn_chart = ctk.CTkButton(btn_frame,
                                   text="📊  Ver Pertinências",
                                   font=("Inter", 13, "bold"),
                                   height=44,
                                   corner_radius=12,
                                   fg_color=CORES["card2"],
                                   hover_color=CORES["border"],
                                   border_width=1,
                                   border_color=CORES["accent"],
                                   command=self._mostrar_pertinencias)
        btn_chart.grid(row=0, column=1, padx=(6, 0), sticky="ew")

    # ── Gráfico embutido (membership functions) ───────────────
    def _build_chart(self, parent):
        ctk.CTkLabel(parent, text="Funções de Pertinência",
                     font=("Inter", 13, "bold"),
                     text_color=CORES["accent3"]).pack(anchor="w", padx=16, pady=(14, 6))

        self.fig = plt.Figure(facecolor=CORES["card"], edgecolor="none")
        self.fig.subplots_adjust(hspace=0.55, wspace=0.35,
                                  left=0.09, right=0.97,
                                  top=0.93, bottom=0.07)

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(fill="both", expand=True,
                                          padx=10, pady=(0, 10))

        self._desenhar_pertinencias()

    def _cores_mf(self):
        return {
            'baixo': '#818cf8', 'baixa': '#818cf8',
            'medio': '#f59e0b', 'media': '#f59e0b',
            'alto':  '#10b981', 'alta':  '#10b981',
            'pobre':     '#ef4444',
            'aceitavel': '#f59e0b',
            'excelente': '#10b981',
        }

    def _desenhar_pertinencias(self):
        self.fig.clear()
        gs = gridspec.GridSpec(2, 2, figure=self.fig,
                               hspace=0.55, wspace=0.35)

        sim = criar_sistema(lower=True)
        sistema = sim.ctrl
        todas_vars = list(sistema.antecedents) + list(sistema.consequents)
        cores = self._cores_mf()

        mapeamento = [
            ('alcool',         gs[0, 0], 'Álcool (% vol)'),
            ('acidez_volatil', gs[0, 1], 'Acidez Volátil (g/dm³)'),
            ('sulfatos',       gs[1, 0], 'Sulfatos (g/dm³)'),
            ('qualidade',      gs[1, 1], 'Qualidade (saída)'),
        ]

        ax_bg    = CORES["card"]
        grid_col = "#2d2d4e"

        for nome_var, gs_pos, titulo in mapeamento:
            var = next((v for v in todas_vars if v.label == nome_var), None)
            ax = self.fig.add_subplot(gs_pos)
            ax.set_facecolor(ax_bg)
            for spine in ax.spines.values():
                spine.set_edgecolor(grid_col)
            ax.tick_params(colors="#94a3b8", labelsize=7)
            ax.set_title(titulo, color="#c084fc", fontsize=8, fontweight="bold")
            ax.set_ylabel("Pertinência", color="#94a3b8", fontsize=7)
            ax.set_ylim(-0.05, 1.15)
            ax.grid(True, linestyle="--", alpha=0.25, color=grid_col)

            if var is None:
                continue
            for termo_nome, termo in var.terms.items():
                cor = cores.get(termo_nome, "#64748b")
                ax.fill_between(var.universe, termo.mf,
                                alpha=0.18, color=cor)
                ax.plot(var.universe, termo.mf,
                        label=termo_nome, linewidth=1.8, color=cor)
            ax.legend(loc="upper right", fontsize=6,
                      facecolor=CORES["card2"], edgecolor=grid_col,
                      labelcolor="#e2e8f0")

        self.canvas.draw()

    # ── Lógica de cálculo ─────────────────────────────────────
    def _calcular(self):
        val_alcool   = self.slider_alcool.get()
        val_acidez   = self.slider_acidez.get()
        val_sulfatos = self.slider_sulfatos.get()

        val_alcool   = np.clip(val_alcool,   8.0,  15.0)
        val_acidez   = np.clip(val_acidez,   0.1,   1.6)
        val_sulfatos = np.clip(val_sulfatos, 0.3,   2.0)

        self.btn_calc.configure(text="⏳  Calculando...", state="disabled")
        self.update_idletasks()

        def run():
            try:
                resultado = inferencia_intervalar_tipo2(
                    val_alcool, val_acidez, val_sulfatos)
                self.after(0, self._exibir_resultado, resultado)
            except Exception as e:
                self.after(0, lambda: messagebox.showerror(
                    "Erro", f"Erro na inferência:\n{e}"))
                self.after(0, lambda: self.btn_calc.configure(
                    text="🔍  Calcular Qualidade", state="normal"))

        threading.Thread(target=run, daemon=True).start()

    def _exibir_resultado(self, resultado):
        vm       = resultado["valor_medio"]
        lower    = resultado["lower"]
        upper    = resultado["upper"]
        intervalo= resultado["intervalo"]
        classe   = classificar(vm)

        cor_map = {
            "POBRE":     CORES["pobre"],
            "ACEITAVEL": CORES["aceitavel"],
            "EXCELENTE": CORES["excelente"],
        }
        cor = cor_map.get(classe, CORES["text"])

        self.lbl_class.configure(text=classe, text_color=cor)
        self.lbl_medio.configure(
            text=f"Valor representativo: {vm:.2f} / 10.00")

        self.card_lower.set(f"{lower:.2f}", CORES["accent3"])
        self.card_upper.set(f"{upper:.2f}", CORES["accent3"])
        self.card_interval.set(
            f"[{intervalo[0]:.2f},  {intervalo[1]:.2f}]", CORES["accent3"])

        self.btn_calc.configure(text="🔍  Calcular Qualidade", state="normal")

        # Atualiza o gráfico com linha vertical da qualidade
        self._destacar_qualidade(vm, cor)

    def _destacar_qualidade(self, vm, cor):
        """Adiciona linha vertical na variável qualidade."""
        ax_qual = self.fig.axes[-1]          # último subplot = qualidade
        # remove linhas de destaque antigas
        for linha in ax_qual.lines:
            if getattr(linha, "_destaque", False):
                linha.remove()
        vl = ax_qual.axvline(vm, color=cor, linewidth=2,
                              linestyle="--", alpha=0.9)
        vl._destaque = True
        self.canvas.draw()

    # ── Pop-up com pertinências em janela separada ─────────────
    def _mostrar_pertinencias(self):
        from vinhos import visualizar_sistema
        threading.Thread(target=visualizar_sistema, daemon=True).start()


# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = App()
    app.mainloop()
