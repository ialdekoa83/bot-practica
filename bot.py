"""
BOT DE PRÁCTICA — opera solo cada día con DINERO FICTICIO y precios REALES
===========================================================================
Cada día de bolsa, después del cierre de Wall Street:
  1. Descarga los precios reales del día.
  2. Aplica las reglas de cada estrategia.
  3. Compra o vende en sus carteras virtuales (10.000 $ cada una al empezar).
  4. Guarda todo en estado.json y actualiza grafica.png.
  5. Te manda un resumen a Telegram.

Estrategias (las ganadoras de nuestras pruebas):
  - Tendencia x2 (principal): SSO (S&P 500 x2) mientras el SPY esté por
    encima de su media de 200 días (+2 % de margen); si cae por debajo
    (-2 %), lo vende todo.
  - Tendencia con margen: lo mismo con el SPY normal.
  - Momentum acciones: cada mes, las 5 acciones que más han subido en
    6 meses. Fuera del mercado si el SPY está por debajo de su media.
  - Referencia: comprar el SPY el primer día y no tocarlo.
"""

import datetime as dt
import json
import os

import numpy as np
import pandas as pd

ARCHIVO_ESTADO = "estado.json"
CAPITAL = 10_000.0
COSTE = 0.001          # 0,1 % por operación (comisión + deslizamiento estimados)
MARGEN = 0.02          # margen del 2 % alrededor de la media de 200 días
TOP_MOMENTUM = 5

ACCIONES = [
    "XOM", "MSFT", "WMT", "AAPL", "JNJ", "PG", "IBM", "JPM", "GE", "CVX",
    "T", "BAC", "KO", "WFC", "PFE", "GOOGL", "ORCL", "CSCO", "INTC", "HPQ",
    "MRK", "PEP", "VZ", "C", "ABT", "COP", "MCD", "QCOM", "DIS", "AMZN",
]

CARTERAS = {
    "tendencia_x2": "Agresivo (Tendencia x2)",
    "momentum": "Cazador (Momentum acciones)",
    "tendencia": "Prudente (Tendencia con margen)",
    "spy": "Perezoso (SPY sin tocar)",
    "trader": "Trader (Comprar caídas)",
}

# Trader: compra tras caídas fuertes (RSI de 2 días < 20) si el índice está en tendencia
# alcista, y vende en cuanto rebota por encima de su media de 5 días. Mitad en cada índice.
TRADER_INDICES = ["SPY", "QQQ"]
TRADER_RSI = 20

# Apodos para darles órdenes por Telegram, p. ej. "/pausar agresivo"
APODOS = {"agresivo": "tendencia_x2", "cazador": "momentum", "prudente": "tendencia", "perezoso": "spy",
          "trader": "trader"}
NOMBRE_APODO = {v: k.capitalize() for k, v in APODOS.items()}

AYUDA = """Órdenes que entiendo (las aplico en mi próxima ejecución):
/pausar <bot> → deja de comprar y vender, conserva lo que tiene
/reanudar <bot> → vuelve a seguir sus reglas
/vender <bot> → lo vende todo y se queda pausado
/estado → te mando el resumen
/ayuda → esta lista
<bot> puede ser: agresivo, cazador, prudente, perezoso, trader o todos"""


# ---------------------------------------------------------------------------
# DATOS
# ---------------------------------------------------------------------------
def descargar_precios():
    import yfinance as yf
    inicio = (dt.date.today() - dt.timedelta(days=700)).isoformat()
    tickers = ACCIONES + ["SPY", "SSO", "QQQ"]
    df = yf.download(tickers, start=inicio, auto_adjust=True, progress=False)
    cierre = df["Close"].ffill()
    if cierre.empty or "SPY" not in cierre:
        raise SystemExit("No se pudieron descargar los precios.")
    # Si Wall Street todavía no ha cerrado hoy, quitamos la vela de hoy (está a medias)
    from zoneinfo import ZoneInfo
    ahora_ny = dt.datetime.now(ZoneInfo("America/New_York"))
    if cierre.index[-1].date() == ahora_ny.date() and ahora_ny.time() < dt.time(16, 30):
        cierre = cierre.iloc[:-1]
    return cierre


# ---------------------------------------------------------------------------
# REGLAS
# ---------------------------------------------------------------------------
def tendencia_alcista(serie):
    """True si el precio está 'dentro' según la media de 200 días con margen."""
    sma = serie.rolling(200).mean()
    dentro = False
    for p, m in zip(serie.values, sma.values):
        if np.isnan(m) or np.isnan(p):
            continue
        if not dentro and p > m * (1 + MARGEN):
            dentro = True
        elif dentro and p < m * (1 - MARGEN):
            dentro = False
    return dentro


def rsi2(serie):
    d = serie.diff()
    sube = d.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    baja = (-d.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    return 100 - 100 / (1 + sube / baja.replace(0, np.nan))


def situacion_trader(cierre):
    """Para cada índice del Trader: RSI-2, si está sobre su media de 200 y su media de 5."""
    info = {}
    for t in TRADER_INDICES:
        c = cierre[t].dropna()
        info[t] = {"precio": round(float(c.iloc[-1]), 2),
                   "rsi2": round(float(rsi2(c).iloc[-1]), 1),
                   "media200": round(float(c.rolling(200).mean().iloc[-1]), 2),
                   "media5": round(float(c.rolling(5).mean().iloc[-1]), 2)}
    return info


def decidir_trader(cartera, cierre, precios, fecha, registro):
    total = valor(cartera, precios)
    sit = situacion_trader(cierre)
    objetivo = {t: n * precios[t] / total for t, n in cartera["posiciones"].items()}
    cambia = False
    for t, x in sit.items():
        dentro = t in cartera["posiciones"]
        if not dentro and x["rsi2"] < TRADER_RSI and x["precio"] > x["media200"]:
            objetivo[t] = 1 / len(TRADER_INDICES)
            cambia = True
        elif dentro and x["precio"] > x["media5"]:
            objetivo.pop(t, None)
            cambia = True
    if cambia:
        ajustar("trader", cartera, objetivo, precios, fecha, registro)


def elegidas_momentum(cierre):
    acc = cierre[[t for t in ACCIONES if t in cierre]]
    subida = acc.iloc[-1] / acc.iloc[-127] - 1                  # últimos ~6 meses
    encima_media = acc.iloc[-1] > acc.rolling(200).mean().iloc[-1]
    return list(subida[encima_media].dropna().nlargest(TOP_MOMENTUM).index)


def foto_mercado(cierre, cart):
    """Datos para la oficina visual: el SPY con su media de 200 días, umbrales y ranking."""
    spy = cierre["SPY"].dropna()
    sma = spy.rolling(200).mean()
    ult, med = spy.iloc[-250:], sma.iloc[-250:]
    tenidas = {t for c in cart.values() for t in c["posiciones"]}
    acc = cierre[[t for t in ACCIONES if t in cierre]]
    subida = (acc.iloc[-1] / acc.iloc[-127] - 1).dropna().sort_values(ascending=False)
    return {
        "fechas": [d.date().isoformat() for d in ult.index],
        "spy": [round(float(x), 2) for x in ult],
        "sma200": [None if np.isnan(x) else round(float(x), 2) for x in med],
        "dentro": tendencia_alcista(spy),
        "entrada": round(float(sma.iloc[-1] * (1 + MARGEN)), 2),
        "salida": round(float(sma.iloc[-1] * (1 - MARGEN)), 2),
        "precios": {t: round(float(cierre[t].iloc[-1]), 2) for t in tenidas | {"SPY", "SSO", "QQQ"} if t in cierre},
        "ranking_momentum": [[t, round(float(v), 4)] for t, v in subida.head(10).items()],
        "trader": situacion_trader(cierre),
    }


# ---------------------------------------------------------------------------
# CARTERAS VIRTUALES
# ---------------------------------------------------------------------------
def valor(cartera, precios):
    return cartera["efectivo"] + sum(n * precios[t] for t, n in cartera["posiciones"].items())


def ajustar(clave, cartera, objetivo, precios, fecha, registro):
    """Lleva la cartera a los pesos objetivo, p. ej. {'SPY': 1.0} o {} (todo en efectivo)."""
    total = valor(cartera, precios)
    pos = cartera["posiciones"]

    # 1) Ventas
    for t in list(pos):
        actual = pos[t] * precios[t]
        deseado = objetivo.get(t, 0) * total
        if actual - deseado > 1:
            vender = pos[t] if deseado == 0 else (actual - deseado) / precios[t]
            cartera["efectivo"] += vender * precios[t] * (1 - COSTE)
            pos[t] -= vender
            if pos[t] < 1e-9:
                del pos[t]
            registro.append(operacion(fecha, clave, "VENTA", t, vender, precios[t]))

    # 2) Compras
    for t, peso in objetivo.items():
        actual = pos.get(t, 0) * precios[t]
        importe = min(peso * total - actual, cartera["efectivo"])
        if importe > 1:
            n = importe * (1 - COSTE) / precios[t]
            cartera["efectivo"] -= importe
            pos[t] = pos.get(t, 0) + n
            registro.append(operacion(fecha, clave, "COMPRA", t, n, precios[t]))


def rotar_momentum(cartera, elegidas, precios, fecha, registro):
    """Vende solo las acciones que salen y reparte el dinero libre entre las que entran."""
    pos = cartera["posiciones"]
    total = valor(cartera, precios)
    if not pos:
        objetivo = {t: 1 / TOP_MOMENTUM for t in elegidas}
    else:
        quedan = [t for t in pos if t in elegidas]
        nuevas = [t for t in elegidas if t not in pos]
        objetivo = {t: pos[t] * precios[t] / total for t in quedan}
        libre = total - sum(pos[t] * precios[t] for t in quedan)
        for t in nuevas:
            objetivo[t] = libre / len(nuevas) / total
    ajustar("momentum", cartera, objetivo, precios, fecha, registro)


def operacion(fecha, clave, tipo, ticker, n, precio):
    return {"fecha": fecha, "cartera": clave, "tipo": tipo, "ticker": ticker,
            "acciones": round(n, 4), "precio": round(float(precio), 2),
            "importe": round(float(n * precio), 2)}


# ---------------------------------------------------------------------------
# ESTADO (se guarda en estado.json entre un día y el siguiente)
# ---------------------------------------------------------------------------
def cargar_estado():
    if os.path.exists(ARCHIVO_ESTADO):
        with open(ARCHIVO_ESTADO, encoding="utf-8") as f:
            estado = json.load(f)
        for k in CARTERAS:                       # bots nuevos empiezan con su capital
            if k not in estado["carteras"]:
                estado["carteras"][k] = {"efectivo": CAPITAL, "posiciones": {}}
                estado.setdefault("altas", {})[k] = None
        return estado
    return {
        "inicio": None, "ultima_fecha": None, "mes_momentum": None,
        "carteras": {k: {"efectivo": CAPITAL, "posiciones": {}} for k in CARTERAS},
        "historial": [], "operaciones": [],
    }


def guardar_estado(estado):
    with open(ARCHIVO_ESTADO, "w", encoding="utf-8") as f:
        json.dump(estado, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# AVISOS
# ---------------------------------------------------------------------------
def credenciales_telegram():
    token = (os.getenv("TELEGRAM_TOKEN") or "").strip().strip('"').strip("'")
    chat = (os.getenv("TELEGRAM_CHAT_ID") or "").strip().strip('"').strip("'")
    if token.lower().startswith("bot") and ":" in token[3:]:
        token = token[3:]
    return token, chat


def leer_ordenes(estado):
    """Lee los mensajes nuevos que le has escrito al bot. Solo obedece a TU chat."""
    token, chat = credenciales_telegram()
    if not token or not chat:
        return []
    import requests
    try:
        r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates",
                         params={"offset": estado.get("telegram_offset", 0) + 1}, timeout=30).json()
    except Exception as e:
        print("No pude leer órdenes de Telegram:", e)
        return []
    ordenes = []
    for u in r.get("result", []):
        estado["telegram_offset"] = max(estado.get("telegram_offset", 0), u["update_id"])
        msg = u.get("message") or {}
        if str(msg.get("chat", {}).get("id")) != chat:
            continue
        texto = (msg.get("text") or "").strip()
        if texto.startswith("/"):
            ordenes.append(texto)
    return ordenes


def aplicar_ordenes(estado, ordenes, precios, fecha, registro):
    pausados = set(estado.get("pausados", []))
    respuestas = []
    for texto in ordenes:
        partes = texto.lower().lstrip("/").split()
        cmd = partes[0].split("@")[0] if partes else ""
        quien = partes[1] if len(partes) > 1 else ""
        if cmd in ("ayuda", "help", "start"):
            respuestas.append(AYUDA)
            continue
        if cmd == "estado":
            respuestas.append("📊 Aquí tienes el resumen.")
            continue
        if cmd not in ("pausar", "reanudar", "vender"):
            respuestas.append(f"❓ No entiendo «{texto}». Escribe /ayuda.")
            continue
        if quien in ("todos", "todo"):
            claves = list(APODOS.values())
        elif quien in APODOS:
            claves = [APODOS[quien]]
        else:
            respuestas.append("❓ ¿A qué bot? Usa agresivo, cazador, prudente, perezoso, trader o todos.")
            continue
        for k in claves:
            nombre = NOMBRE_APODO[k]
            if cmd == "pausar":
                pausados.add(k)
                respuestas.append(f"⏸️ {nombre} pausado: no comprará ni venderá hasta /reanudar {nombre.lower()}.")
            elif cmd == "reanudar":
                pausados.discard(k)
                respuestas.append(f"▶️ {nombre} vuelve a seguir sus reglas.")
            else:
                if estado["carteras"][k]["posiciones"]:
                    ajustar(k, estado["carteras"][k], {}, precios, fecha, registro)
                pausados.add(k)
                respuestas.append(f"🛑 {nombre} lo ha vendido todo y queda pausado.")
    estado["pausados"] = sorted(pausados)
    return respuestas


def telegram(texto, imagen=None):
    print(texto)
    token, chat = credenciales_telegram()
    if not token or not chat:
        print("(Telegram no configurado: el mensaje solo se muestra aquí)")
        return
    import requests
    url = f"https://api.telegram.org/bot{token}"
    r = requests.post(f"{url}/sendMessage", data={"chat_id": chat, "text": texto}, timeout=30)
    if not r.ok:
        print("Error enviando a Telegram:", r.text)
    if imagen and os.path.exists(imagen):
        with open(imagen, "rb") as f:
            requests.post(f"{url}/sendPhoto", data={"chat_id": chat}, files={"photo": f}, timeout=60)


# ---------------------------------------------------------------------------
# BRÓKER DEMO (Alpaca, cuenta de práctica)
# La cuenta copia tres estrategias, con un tercio del dinero cada una:
# Tendencia x2 (Agresivo), Momentum (Cazador) y Comprar caídas (Trader). Las órdenes se mandan tras el cierre y Alpaca
# las ejecuta en la apertura del siguiente día de bolsa.
# ---------------------------------------------------------------------------
ALPACA_URL = "https://paper-api.alpaca.markets/v2"
ESTRATEGIAS_BROKER = {"tendencia_x2": 1 / 3, "momentum": 1 / 3, "trader": 1 / 3}


def alpaca(metodo, ruta, **kw):
    import requests
    cabeceras = {"APCA-API-KEY-ID": os.getenv("ALPACA_KEY", "").strip(),
                 "APCA-API-SECRET-KEY": os.getenv("ALPACA_SECRET", "").strip()}
    r = requests.request(metodo, ALPACA_URL + ruta, headers=cabeceras, timeout=30, **kw)
    if not r.ok:
        raise RuntimeError(f"{metodo} {ruta}: {r.status_code} {r.text[:200]}")
    return r.json() if r.text else {}


def dueno(t, cart):
    """Qué bot es el dueño de un ticker en Alpaca."""
    for clave in ESTRATEGIAS_BROKER:
        if t in cart[clave]["posiciones"]:
            return clave
    if t == "SSO":
        return "tendencia_x2"
    return "trader" if t in TRADER_INDICES else "momentum"


def etiqueta(clave, t):
    """Etiqueta que verás en cada orden de Alpaca, p. ej. agresivo-SSO-20261218-a1b2."""
    import uuid
    return f"{NOMBRE_APODO[clave].lower()}-{t}-{dt.date.today():%Y%m%d}-{uuid.uuid4().hex[:6]}"


def reparto_broker(actuales, efectivo, cart):
    """Cuánto vale ahora en Alpaca lo de cada bot."""
    por_bot = {k: 0.0 for k in ESTRATEGIAS_BROKER}
    for t, v in actuales.items():
        por_bot[dueno(t, cart)] = por_bot.get(dueno(t, cart), 0.0) + v
    lineas = [f"   {NOMBRE_APODO[k]}: {num(v)} $ invertidos" for k, v in por_bot.items()]
    lineas.append(f"   Efectivo sin invertir: {num(efectivo if abs(efectivo) >= 0.5 else 0)} $")
    return lineas


def sincronizar_broker(cart, precios, forzar=False):
    """Ajusta la cuenta demo para que tenga las mismas posiciones (en proporción)
    que las carteras virtuales elegidas. Cada orden lleva el nombre del bot.
    Devuelve líneas para el mensaje."""
    if not os.getenv("ALPACA_KEY") or not os.getenv("ALPACA_SECRET"):
        return []
    try:
        alpaca("DELETE", "/orders")                              # cancela órdenes viejas sin ejecutar
        cuenta = alpaca("GET", "/account")
        total, efectivo = float(cuenta["equity"]), float(cuenta.get("cash", 0))
        posiciones = alpaca("GET", "/positions")
        actuales = {p["symbol"]: float(p["market_value"]) for p in posiciones}
        cantidades = {p["symbol"]: float(p["qty"]) for p in posiciones}
        cabecera = ["", f"🏦 Bróker demo (Alpaca): {num(total)} $"] + reparto_broker(actuales, efectivo, cart)

        objetivo = {}
        for clave, parte in ESTRATEGIAS_BROKER.items():
            c = cart[clave]
            v = valor(c, precios)
            for t, n in c["posiciones"].items():
                objetivo[t] = objetivo.get(t, 0) + n * precios[t] / v * parte * total

        enviadas = []
        mismas = set(actuales) == {t for t, v in objetivo.items() if v > 0}
        if mismas and not forzar:                                # nada ha cambiado: no tocar
            return cabecera + ["Sin órdenes nuevas."]
        minimo = max(50.0, 0.02 * total / len(ESTRATEGIAS_BROKER) / TOP_MOMENTUM)
        tickers = set(actuales) | set(objetivo)
        for t in sorted(tickers, key=lambda t: objetivo.get(t, 0) - actuales.get(t, 0)):   # ventas primero
            dif = objetivo.get(t, 0) - actuales.get(t, 0)
            if abs(dif) < minimo:
                continue
            bot = NOMBRE_APODO[dueno(t, cart)]
            orden = {"symbol": t, "type": "market", "time_in_force": "day",
                     "client_order_id": etiqueta(dueno(t, cart), t)}
            if objetivo.get(t, 0) == 0:
                alpaca("POST", "/orders", json={**orden, "side": "sell", "qty": str(cantidades.get(t, 0))})
                enviadas.append(f"🔴 {bot}: VENDER todo {t}")
            elif dif < 0:
                qty = round(-dif / float(precios[t]), 4)
                alpaca("POST", "/orders", json={**orden, "side": "sell", "qty": str(qty)})
                enviadas.append(f"🔴 {bot}: VENDER {num(qty, 2)} {t}")
            else:
                alpaca("POST", "/orders", json={**orden, "side": "buy", "notional": f"{dif:.2f}"})
                enviadas.append(f"🟢 {bot}: COMPRAR {num(dif)} $ de {t}")

        return cabecera + (["Órdenes enviadas (se ejecutan en la próxima apertura):"] + enviadas
                           if enviadas else ["Sin órdenes nuevas."])
    except Exception as e:
        print("Error con Alpaca:", e)
        return ["", f"⚠️ Error con el bróker demo: {str(e)[:150]}"]


def dibujar(estado):
    if len(estado["historial"]) < 2:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = pd.DataFrame([{"fecha": x["fecha"], **x["valores"]} for x in estado["historial"]])
    h["fecha"] = pd.to_datetime(h["fecha"])
    h = h.set_index("fecha")
    fig, ax = plt.subplots(figsize=(10, 5))
    for k, nombre in CARTERAS.items():
        ax.plot(h[k], "--" if k == "spy" else "-", label=nombre, lw=1.8)
    ax.axhline(CAPITAL, color="grey", lw=0.8)
    ax.set_title("Mis bots: carteras virtuales en vivo")
    ax.set_ylabel("Valor ($)")
    ax.legend(); ax.grid(alpha=.3)
    fig.autofmt_xdate(); plt.tight_layout()
    plt.savefig("grafica.png", dpi=120)
    plt.close(fig)
    return "grafica.png"


def num(x, dec=0):
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def resumen(estado, hoy, mercado_bien, fecha, prueba=False, respuestas=()):
    """Prepara el mensaje de Telegram (y la gráfica si toca)."""
    cart = estado["carteras"]
    valores = estado["historial"][-1]["valores"]
    lineas = [f"🤖 Bot de práctica — {fecha}" + (" (mensaje de prueba)" if prueba else "")]
    if mercado_bien is not None:
        lineas.append(f"Mercado: {'🟢 tendencia alcista' if mercado_bien else '🔴 tendencia bajista (fuera)'}")
    lineas.append("")
    if respuestas:
        lineas += ["📨 Tus órdenes:"] + list(respuestas) + [""]
    if hoy:
        lineas.append("Operaciones de hoy:")
        for o in hoy:
            icono = "🟢" if o["tipo"] == "COMPRA" else "🔴"
            lineas.append(f"{icono} {CARTERAS[o['cartera']]}: {o['tipo']} {num(o['acciones'], 2)} "
                          f"{o['ticker']} a {num(o['precio'], 2)} $ ({num(o['importe'])} $)")
    elif not prueba:
        lineas.append("Hoy no hay operaciones.")
    lineas += ["", f"Carteras (empezaron con {num(CAPITAL)} $ el {estado['inicio']}):"]
    for i, (k, v) in enumerate(sorted(valores.items(), key=lambda x: -x[1]), 1):
        pct = f"{v / CAPITAL - 1:+.1%}".replace(".", ",")
        lineas.append(f"{i}. {CARTERAS[k]}: {num(v)} $ ({pct})")
    if estado.get("pausados"):
        lineas += ["", "⏸️ Pausados: " + ", ".join(NOMBRE_APODO[k] for k in estado["pausados"])]
    if cart["momentum"]["posiciones"]:
        lineas += ["", "Acciones del Cazador: " + ", ".join(sorted(cart["momentum"]["posiciones"]))]
    es_viernes = dt.date.fromisoformat(fecha).weekday() == 4
    imagen = "grafica.png" if (es_viernes or hoy or prueba) and os.path.exists("grafica.png") else None
    return "\n".join(lineas).replace("\n\n\n", "\n\n"), imagen


# ---------------------------------------------------------------------------
# PROGRAMA PRINCIPAL
# ---------------------------------------------------------------------------
def fecha_anterior_completa(cierre):
    return cierre.index[-1].date().isoformat()


def main():
    estado = cargar_estado()
    cierre = descargar_precios()
    fecha = cierre.index[-1].date().isoformat()
    precios = cierre.iloc[-1]
    ordenes = leer_ordenes(estado)

    # Arreglo: si el último día se guardó con la bolsa aún abierta y no operó, se rehace
    ult = estado["historial"][-1] if estado["historial"] else None
    if (ult and ult["fecha"] == estado["ultima_fecha"] and not ult.get("completo")
            and ult["fecha"] > fecha_anterior_completa(cierre)
            and not any(o["fecha"] == ult["fecha"] for o in estado["operaciones"])):
        estado["historial"].pop()
        estado["ultima_fecha"] = estado["historial"][-1]["fecha"] if estado["historial"] else None
    elif (ult and ult["fecha"] == fecha and not ult.get("completo")
            and not any(o["fecha"] == fecha for o in estado["operaciones"])):
        estado["historial"].pop()
        estado["ultima_fecha"] = estado["historial"][-1]["fecha"] if estado["historial"] else None

    if estado["ultima_fecha"] == fecha:
        print(f"Ya procesado {fecha} (festivo o ejecución repetida). Las reglas no operan.")
        if ordenes:                                          # órdenes tuyas: se aplican ya
            hoy = []
            respuestas = aplicar_ordenes(estado, ordenes, precios, fecha, hoy)
            if estado["historial"]:
                estado["historial"][-1]["valores"] = {k: round(valor(estado["carteras"][k], precios), 2)
                                                      for k in CARTERAS}
            estado["operaciones"].extend(hoy)
            estado["mercado"] = foto_mercado(cierre, estado["carteras"])
            guardar_estado(estado)
            dibujar(estado)
            texto, imagen = resumen(estado, hoy, None, fecha, respuestas=respuestas)
            telegram(texto + "\n".join(sincronizar_broker(estado["carteras"], precios, forzar=True)), imagen)
        elif os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch" and estado["historial"]:
            estado["mercado"] = foto_mercado(cierre, estado["carteras"])
            guardar_estado(estado)
            texto, imagen = resumen(estado, [], None, fecha, prueba=True)
            telegram(texto + "\n".join(sincronizar_broker(estado["carteras"], precios)), imagen)
        else:
            guardar_estado(estado)
        return

    cart = estado["carteras"]
    hoy = []
    respuestas = aplicar_ordenes(estado, ordenes, precios, fecha, hoy) if ordenes else []
    pausados = set(estado.get("pausados", []))

    # --- Reglas del día -----------------------------------------------------
    mercado_bien = tendencia_alcista(cierre["SPY"])

    # Tendencia x2 y tendencia normal
    for clave, ticker in [("tendencia_x2", "SSO"), ("tendencia", "SPY")]:
        if clave in pausados:
            continue
        invertida = bool(cart[clave]["posiciones"])
        if mercado_bien and not invertida:
            ajustar(clave, cart[clave], {ticker: 1.0}, precios, fecha, hoy)
        elif not mercado_bien and invertida:
            ajustar(clave, cart[clave], {}, precios, fecha, hoy)

    # Momentum: rota a primeros de mes, o al volver a entrar; sale si el mercado va mal
    mes = fecha[:7]
    m = cart["momentum"]
    if "momentum" in pausados:
        pass
    elif not mercado_bien and m["posiciones"]:
        ajustar("momentum", m, {}, precios, fecha, hoy)
    elif mercado_bien and (estado["mes_momentum"] != mes or not m["posiciones"]):
        rotar_momentum(m, elegidas_momentum(cierre), precios, fecha, hoy)
        estado["mes_momentum"] = mes

    # Trader: compra caídas y vende rebotes
    if "trader" not in pausados:
        decidir_trader(cart["trader"], cierre, precios, fecha, hoy)
        if estado.get("altas", {}).get("trader", "x") is None:
            estado["altas"]["trader"] = fecha

    # Referencia: compra el primer día y no vuelve a tocar
    if estado["inicio"] is None:
        ajustar("spy", cart["spy"], {"SPY": 1.0}, precios, fecha, hoy)
        estado["inicio"] = fecha

    # --- Guardar ------------------------------------------------------------
    valores = {k: round(valor(cart[k], precios), 2) for k in CARTERAS}
    estado["historial"].append({"fecha": fecha, "valores": valores, "completo": True})
    estado["operaciones"].extend(hoy)
    estado["ultima_fecha"] = fecha
    estado["mercado"] = foto_mercado(cierre, cart)
    guardar_estado(estado)
    grafica = dibujar(estado)

    texto, imagen = resumen(estado, hoy, mercado_bien, fecha, respuestas=respuestas)
    opero = any(o["cartera"] in ESTRATEGIAS_BROKER for o in hoy)
    lineas_broker = sincronizar_broker(cart, precios, forzar=opero)
    telegram(texto + "\n".join(lineas_broker), imagen)


if __name__ == "__main__":
    main()
