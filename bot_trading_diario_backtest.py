"""
TRADING DIARIO — BACKTEST
=========================
¿Habría ganado dinero un bot que compra y vende casi a diario?

Prueba 3 estrategias de corto plazo sobre el SPY (S&P 500) y el QQQ (Nasdaq)
desde el año 2000, con costes realistas, y las compara con no hacer nada.

  1. Comprar caídas (RSI-2): compra tras 1-3 días de caídas fuertes si el índice
     está en tendencia alcista; vende en cuanto rebota. Operaciones de pocos días.
  2. Efecto noche: compra cada día al cierre y vende a la apertura siguiente.
     (Y su contrario, el "efecto día": compra a la apertura y vende al cierre.)
  3. Ruptura corta: compra cuando el precio supera su máximo de los últimos
     10 días; vende si cae por debajo del mínimo de 5 días o a los 10 días.

Reglas anti-trampa: la señal se calcula con el cierre de un día y la orden se
ejecuta en la apertura del día siguiente (salvo el efecto noche, que compra
al cierre a propósito).

En Google Colab:
    !pip install yfinance -q
    !python bot_trading_diario_backtest.py
    from IPython.display import Image
    Image("trading_diario_SPY.png")
"""

import argparse
import numpy as np
import pandas as pd

CAPITAL = 10_000.0


# ---------------------------------------------------------------------------
def descargar(ticker, inicio):
    import yfinance as yf
    df = yf.download(ticker, start=inicio, auto_adjust=True, progress=False)
    if df.empty:
        raise SystemExit(f"No hay datos para {ticker}.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close"]].dropna()


def rsi(c, n=2):
    d = c.diff()
    sube = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    baja = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + sube / baja.replace(0, np.nan))


# ---------------------------------------------------------------------------
# Convierte "en qué días estoy dentro" en rentabilidades diarias, comprando y
# vendiendo en la APERTURA y pagando el coste en cada compra y cada venta.
# ---------------------------------------------------------------------------
def rentabilidad_desde_posicion(df, dentro, coste):
    O, C = df["Open"], df["Close"]
    p = dentro.astype(float)
    antes = p.shift(1).fillna(0)
    sigue = (p == 1) & (antes == 1)
    entra = (p == 1) & (antes == 0)
    sale = (p == 0) & (antes == 1)
    r = pd.Series(0.0, index=df.index)
    r[sigue] = (C / C.shift(1) - 1)[sigue]
    r[entra] = (C / O - 1)[entra] - coste
    r[sale] = (O / C.shift(1) - 1)[sale] - coste
    operaciones = int(entra.sum())
    return r.fillna(0), operaciones


def senal_rsi2(df, umbral=10):
    """Día de bolsa en el que se está dentro (la decisión es del cierre anterior)."""
    c = df["Close"]
    r2, sma200, sma5 = rsi(c), c.rolling(200).mean(), c.rolling(5).mean()
    dentro, estado = [], False
    for i in range(len(df)):
        dentro.append(estado)                         # hoy se aplica lo decidido ayer
        if np.isnan(sma200.iloc[i]):
            continue
        if not estado and r2.iloc[i] < umbral and c.iloc[i] > sma200.iloc[i]:
            estado = True
        elif estado and c.iloc[i] > sma5.iloc[i]:
            estado = False
    return pd.Series(dentro, index=df.index)


def senal_ruptura(df, ventana=10, salida=5, max_dias=10):
    c, h, l = df["Close"], df["High"], df["Low"]
    maximo = h.rolling(ventana).max().shift(1)
    minimo = l.rolling(salida).min().shift(1)
    dentro, estado, dias = [], False, 0
    for i in range(len(df)):
        dentro.append(estado)
        if np.isnan(maximo.iloc[i]):
            continue
        if estado:
            dias += 1
            if c.iloc[i] < minimo.iloc[i] or dias >= max_dias:
                estado = False
        elif c.iloc[i] > maximo.iloc[i]:
            estado, dias = True, 0
    return pd.Series(dentro, index=df.index)


def estrategias(df, coste):
    O, C = df["Open"], df["Close"]
    res = {}
    res["Comprar caídas (RSI-2)"] = rentabilidad_desde_posicion(df, senal_rsi2(df), coste)
    res["Ruptura corta (10 días)"] = rentabilidad_desde_posicion(df, senal_ruptura(df), coste)
    noche = (O / C.shift(1) - 1 - 2 * coste).fillna(0)
    dia = (C / O - 1 - 2 * coste).fillna(0)
    res["Efecto noche (cierre → apertura)"] = (noche, len(df))
    res["Efecto día (apertura → cierre)"] = (dia, len(df))
    res["Comprar y mantener (no hacer nada)"] = ((C / C.shift(1) - 1).fillna(0), 1)
    return res


def metricas(r, ops):
    r = r.iloc[200:]                                   # mismo periodo para todas
    curva = CAPITAL * (1 + r).cumprod()
    anos = len(r) / 252
    cagr = (curva.iloc[-1] / CAPITAL) ** (1 / anos) - 1
    vol = r.std() * np.sqrt(252)
    return curva, {
        "Dinero final": f"{curva.iloc[-1]:,.0f}".replace(",", "."),
        "Rentab. anual": f"{cagr:+.1%}",
        "Peor caída": f"{(curva / curva.cummax() - 1).min():.0%}",
        "Sharpe": f"{r.mean() / r.std() * np.sqrt(252):.2f}" if r.std() > 0 else "-",
        "Días invertido": f"{(r != 0).mean():.0%}",
        "Operaciones": str(ops),
        "_c": cagr,
    }


def analizar(ticker, inicio, coste):
    df = descargar(ticker, inicio)
    print("\n" + "=" * 86)
    print(f" TRADING DIARIO EN {ticker} — {df.index[200]:%Y} a {df.index[-1]:%Y}"
          f"  (coste {coste:.2%} por compra y por venta, sin impuestos)")
    print("=" * 86)
    curvas, filas = {}, {}
    for nombre, (r, ops) in estrategias(df, coste).items():
        curvas[nombre], filas[nombre] = metricas(r, ops)
    tabla = pd.DataFrame(filas).T.sort_values("_c", ascending=False).drop(columns="_c")
    print(tabla.to_string())

    # ¿Cuánto importan los costes?
    print(f"\n¿CUÁNTO IMPORTAN LOS COSTES? Rentabilidad anual según el coste por operación ({ticker}):")
    t = {}
    for c in (0.0, 0.0005, 0.001, 0.002):
        fila = {}
        for nombre, (r, ops) in estrategias(df, c).items():
            fila[nombre] = f"{metricas(r, ops)[1]['_c']:+.1%}"
        t[f"coste {c:.2%}"] = fila
    print(pd.DataFrame(t).to_string())

    # ¿Es casualidad? Cambiamos los parámetros
    print(f"\nPRUEBA DE SENSIBILIDAD ({ticker}, coste {coste:.2%}):")
    sens = {}
    for u in (5, 10, 20, 30):
        r, ops = rentabilidad_desde_posicion(df, senal_rsi2(df, u), coste)
        sens[f"Comprar caídas: RSI < {u}"] = metricas(r, ops)[1]
    for v in (5, 10, 20, 50):
        r, ops = rentabilidad_desde_posicion(df, senal_ruptura(df, v, max(2, v // 2), v), coste)
        sens[f"Ruptura: máximo de {v} días"] = metricas(r, ops)[1]
    print(pd.DataFrame(sens).T[["Rentab. anual", "Peor caída", "Sharpe", "Operaciones"]].to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colores = {"Comprar caídas (RSI-2)": "#17becf", "Ruptura corta (10 días)": "#9467bd",
               "Efecto noche (cierre → apertura)": "#1f2a44", "Efecto día (apertura → cierre)": "#d62728",
               "Comprar y mantener (no hacer nada)": "#ff7f0e"}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    for nombre, c in curvas.items():
        a1.plot(c, "--" if "mantener" in nombre else "-", label=nombre, color=colores.get(nombre), lw=1.6)
        a2.plot(c / c.cummax() - 1, color=colores.get(nombre), lw=1)
    a1.set_yscale("log"); a1.set_ylabel("Capital (escala logarítmica)")
    a1.set_title(f"Trading diario en {ticker} vs. no hacer nada (coste {coste:.2%} por operación)")
    a1.legend(fontsize=9); a1.grid(alpha=.3, which="both")
    a2.set_ylabel("Caída desde máximo"); a2.grid(alpha=.3)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    plt.tight_layout()
    archivo = f"trading_diario_{ticker}.png"
    plt.savefig(archivo, dpi=120)
    print(f"\nGráfica guardada: {archivo}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default="SPY,QQQ")
    ap.add_argument("--inicio", default="2000-01-01")
    ap.add_argument("--coste", type=float, default=0.0005, help="coste por compra y por venta (0.0005 = 0,05 %)")
    a = ap.parse_args()
    for t in a.tickers.split(","):
        analizar(t.strip(), a.inicio, a.coste)


if __name__ == "__main__":
    main()
