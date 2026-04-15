# -*- coding: utf-8 -*-
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt


# =============================================================
# 1. Criacao do sistema fuzzy (lower ou upper)
# =============================================================

def criar_sistema(lower=True):
    """
    Cria um sistema de inferencia fuzzy tipo-1 para qualidade de vinho.
    lower=True  -> versao conservadora (fronteiras mais estreitas)
    lower=False -> versao permissiva  (fronteiras mais largas)
    Juntas, simulam um sistema fuzzy intervalar tipo-2 aproximado.
    """

    # --------------------------------------------------------
    # Universos de discurso
    # --------------------------------------------------------
    alcool        = ctrl.Antecedent(np.arange(8,    15.1,  0.1),  'alcool')
    acidez_volatil = ctrl.Antecedent(np.arange(0.1,  1.61,  0.01), 'acidez_volatil')
    sulfatos      = ctrl.Antecedent(np.arange(0.3,  2.01,  0.01), 'sulfatos')
    qualidade     = ctrl.Consequent(np.arange(0,    10.1,  0.1),  'qualidade')

    # --------------------------------------------------------
    # Funcoes de pertinencia
    # --------------------------------------------------------
    if lower:
        # Versao conservadora: fronteiras mais estreitas
        alcool['baixo'] = fuzz.trapmf(alcool.universe, [8.0,  8.0,  9.5,  10.5])
        alcool['medio'] = fuzz.trimf( alcool.universe, [9.5,  11.5, 13.0])
        alcool['alto']  = fuzz.trapmf(alcool.universe, [12.0, 13.5, 15.0, 15.0])

        acidez_volatil['baixa'] = fuzz.trapmf(acidez_volatil.universe, [0.10, 0.10, 0.30, 0.50])
        acidez_volatil['media'] = fuzz.trimf( acidez_volatil.universe, [0.40, 0.75, 1.10])
        acidez_volatil['alta']  = fuzz.trapmf(acidez_volatil.universe, [0.90, 1.20, 1.60, 1.60])

        sulfatos['baixo'] = fuzz.trapmf(sulfatos.universe, [0.30, 0.30, 0.55, 0.80])
        sulfatos['medio'] = fuzz.trimf( sulfatos.universe, [0.65, 0.95, 1.25])
        sulfatos['alto']  = fuzz.trapmf(sulfatos.universe, [1.10, 1.45, 2.00, 2.00])

        qualidade['pobre']     = fuzz.trapmf(qualidade.universe, [0.0, 0.0, 2.5, 4.5])
        qualidade['aceitavel'] = fuzz.trimf( qualidade.universe, [3.5, 5.5, 7.5])
        qualidade['excelente'] = fuzz.trapmf(qualidade.universe, [6.5, 8.0, 10.0, 10.0])

    else:
        # Versao permissiva: fronteiras mais largas
        alcool['baixo'] = fuzz.trapmf(alcool.universe, [8.0,  8.0,  10.0, 11.5])
        alcool['medio'] = fuzz.trimf( alcool.universe, [9.0,  11.5, 13.5])
        alcool['alto']  = fuzz.trapmf(alcool.universe, [11.0, 12.5, 15.0, 15.0])

        acidez_volatil['baixa'] = fuzz.trapmf(acidez_volatil.universe, [0.10, 0.10, 0.40, 0.60])
        acidez_volatil['media'] = fuzz.trimf( acidez_volatil.universe, [0.35, 0.75, 1.15])
        acidez_volatil['alta']  = fuzz.trapmf(acidez_volatil.universe, [0.80, 1.10, 1.60, 1.60])

        sulfatos['baixo'] = fuzz.trapmf(sulfatos.universe, [0.30, 0.30, 0.65, 0.90])
        sulfatos['medio'] = fuzz.trimf( sulfatos.universe, [0.55, 0.95, 1.35])
        sulfatos['alto']  = fuzz.trapmf(sulfatos.universe, [1.00, 1.40, 2.00, 2.00])

        qualidade['pobre']     = fuzz.trapmf(qualidade.universe, [0.0, 0.0, 3.0, 5.0])
        qualidade['aceitavel'] = fuzz.trimf( qualidade.universe, [3.0, 5.5, 8.0])
        qualidade['excelente'] = fuzz.trapmf(qualidade.universe, [6.0, 7.5, 10.0, 10.0])

    # --------------------------------------------------------
    # Regras fuzzy — 27 combinacoes (3 x 3 x 3)
    # Logica: alcool alto ajuda, acidez alta prejudica, sulfatos medios/altos ajudam
    # --------------------------------------------------------
    regras = [
        # --- Alcool ALTO ---
        ctrl.Rule(alcool['alto'] & acidez_volatil['baixa'] & sulfatos['alto'],  qualidade['excelente']),
        ctrl.Rule(alcool['alto'] & acidez_volatil['baixa'] & sulfatos['medio'], qualidade['excelente']),
        ctrl.Rule(alcool['alto'] & acidez_volatil['baixa'] & sulfatos['baixo'], qualidade['aceitavel']),
        ctrl.Rule(alcool['alto'] & acidez_volatil['media'] & sulfatos['alto'],  qualidade['excelente']),
        ctrl.Rule(alcool['alto'] & acidez_volatil['media'] & sulfatos['medio'], qualidade['aceitavel']),
        ctrl.Rule(alcool['alto'] & acidez_volatil['media'] & sulfatos['baixo'], qualidade['aceitavel']),
        ctrl.Rule(alcool['alto'] & acidez_volatil['alta']  & sulfatos['alto'],  qualidade['pobre']),
        ctrl.Rule(alcool['alto'] & acidez_volatil['alta']  & sulfatos['medio'], qualidade['pobre']),
        ctrl.Rule(alcool['alto'] & acidez_volatil['alta']  & sulfatos['baixo'], qualidade['pobre']),

        # --- Alcool MEDIO ---
        ctrl.Rule(alcool['medio'] & acidez_volatil['baixa'] & sulfatos['alto'],  qualidade['aceitavel']),
        ctrl.Rule(alcool['medio'] & acidez_volatil['baixa'] & sulfatos['medio'], qualidade['aceitavel']),
        ctrl.Rule(alcool['medio'] & acidez_volatil['baixa'] & sulfatos['baixo'], qualidade['aceitavel']),
        ctrl.Rule(alcool['medio'] & acidez_volatil['media'] & sulfatos['alto'],  qualidade['aceitavel']),
        ctrl.Rule(alcool['medio'] & acidez_volatil['media'] & sulfatos['medio'], qualidade['aceitavel']),
        ctrl.Rule(alcool['medio'] & acidez_volatil['media'] & sulfatos['baixo'], qualidade['pobre']),
        ctrl.Rule(alcool['medio'] & acidez_volatil['alta']  & sulfatos['alto'],  qualidade['pobre']),
        ctrl.Rule(alcool['medio'] & acidez_volatil['alta']  & sulfatos['medio'], qualidade['pobre']),
        ctrl.Rule(alcool['medio'] & acidez_volatil['alta']  & sulfatos['baixo'], qualidade['pobre']),

        # --- Alcool BAIXO ---
        ctrl.Rule(alcool['baixo'] & acidez_volatil['baixa'] & sulfatos['alto'],  qualidade['aceitavel']),
        ctrl.Rule(alcool['baixo'] & acidez_volatil['baixa'] & sulfatos['medio'], qualidade['pobre']),
        ctrl.Rule(alcool['baixo'] & acidez_volatil['baixa'] & sulfatos['baixo'], qualidade['pobre']),
        ctrl.Rule(alcool['baixo'] & acidez_volatil['media'] & sulfatos['alto'],  qualidade['pobre']),
        ctrl.Rule(alcool['baixo'] & acidez_volatil['media'] & sulfatos['medio'], qualidade['pobre']),
        ctrl.Rule(alcool['baixo'] & acidez_volatil['media'] & sulfatos['baixo'], qualidade['pobre']),
        ctrl.Rule(alcool['baixo'] & acidez_volatil['alta']  & sulfatos['alto'],  qualidade['pobre']),
        ctrl.Rule(alcool['baixo'] & acidez_volatil['alta']  & sulfatos['medio'], qualidade['pobre']),
        ctrl.Rule(alcool['baixo'] & acidez_volatil['alta']  & sulfatos['baixo'], qualidade['pobre']),
    ]

    sistema = ctrl.ControlSystem(regras)
    simulador = ctrl.ControlSystemSimulation(sistema)
    return simulador


# =============================================================
# 2. Inferencia intervalar tipo-2 aproximada
# =============================================================

def inferencia_intervalar_tipo2(val_alcool, val_acidez, val_sulfatos):
    sim_lower = criar_sistema(lower=True)
    sim_upper = criar_sistema(lower=False)

    for sim in [sim_lower, sim_upper]:
        sim.input['alcool']         = val_alcool
        sim.input['acidez_volatil'] = val_acidez
        sim.input['sulfatos']       = val_sulfatos

    sim_lower.compute()
    sim_upper.compute()

    y_lower = sim_lower.output['qualidade']
    y_upper = sim_upper.output['qualidade']

    intervalo   = (min(y_lower, y_upper), max(y_lower, y_upper))
    valor_medio = sum(intervalo) / 2

    return {
        'lower': y_lower,
        'upper': y_upper,
        'intervalo': intervalo,
        'valor_medio': valor_medio
    }


# =============================================================
# 3. Classificacao textual
# =============================================================

def classificar(valor):
    if valor < 4.0:
        return "POBRE"
    elif valor < 7.0:
        return "ACEITAVEL"
    else:
        return "EXCELENTE"


# =============================================================
# 4. Visualizacao das funcoes de pertinencia
# =============================================================

def visualizar_sistema():
    sim = criar_sistema(lower=True)
    sistema = sim.ctrl

    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 8))
    fig.suptitle('Funcoes de Pertinencia - Sistema Fuzzy de Qualidade de Vinho',
                 fontsize=13, fontweight='bold')

    cores = {
        'baixo': 'steelblue',  'baixa': 'steelblue',
        'medio': 'darkorange', 'media': 'darkorange',
        'alto':  'forestgreen','alta':  'forestgreen',
        'pobre':     'indianred',
        'aceitavel': 'goldenrod',
        'excelente': 'mediumseagreen',
    }

    mapeamento = [
        ('alcool',         axes[0, 0], 'Alcool (% vol)'),
        ('acidez_volatil', axes[0, 1], 'Acidez Volatil (g/dm3)'),
        ('sulfatos',       axes[1, 0], 'Sulfatos (g/dm3)'),
        ('qualidade',      axes[1, 1], 'Qualidade (saida)'),
    ]

    todas_vars = list(sistema.antecedents) + list(sistema.consequents)

    for nome_var, ax, titulo in mapeamento:
        var = next((v for v in todas_vars if v.label == nome_var), None)
        if var is None:
            continue
        for termo_nome, termo in var.terms.items():
            cor = cores.get(termo_nome, 'gray')
            ax.plot(var.universe, termo.mf, label=termo_nome, linewidth=2, color=cor)
        ax.set_title(titulo, fontweight='bold')
        ax.set_ylabel('Pertinencia')
        ax.set_ylim(-0.05, 1.1)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    plt.show()


# =============================================================
# 5. Programa principal
# =============================================================

if __name__ == "__main__":
    print("=" * 55)
    print("  Sistema Fuzzy Tipo-2 - Qualidade de Vinho Tinto")
    print("=" * 55)
    print()

    try:
        val_alcool   = float(input("Digite o teor de alcool      [8.0 - 15.0 %]:     "))
        val_acidez   = float(input("Digite a acidez volatil      [0.1 - 1.6  g/dm3]: "))
        val_sulfatos = float(input("Digite o teor de sulfatos    [0.3 - 2.0  g/dm3]: "))
    except ValueError:
        print("Entrada invalida. Utilize valores numericos.")
        exit(1)

    # Garante que os valores estao dentro dos universos definidos
    val_alcool   = np.clip(val_alcool,   8.0,  15.0)
    val_acidez   = np.clip(val_acidez,   0.1,   1.6)
    val_sulfatos = np.clip(val_sulfatos, 0.3,   2.0)

    print()

    try:
        resultado = inferencia_intervalar_tipo2(val_alcool, val_acidez, val_sulfatos)
    except Exception as e:
        print(f"Erro na inferencia: {e}")
        exit(1)

    print("=" * 55)
    print(f"  Alcool:   {val_alcool:.2f} %")
    print(f"  Acidez:   {val_acidez:.2f} g/dm3")
    print(f"  Sulfatos: {val_sulfatos:.2f} g/dm3")
    print("-" * 55)
    print(f"  Saida lower (conservadora): {resultado['lower']:.2f}")
    print(f"  Saida upper (permissiva):   {resultado['upper']:.2f}")
    print(f"  Intervalo tipo-2:  [{resultado['intervalo'][0]:.2f}, {resultado['intervalo'][1]:.2f}]")
    print(f"  Valor representativo:       {resultado['valor_medio']:.2f}")
    print(f"  Classificacao:              {classificar(resultado['valor_medio'])}")
    print("=" * 55)

    visualizar_sistema()