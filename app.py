"""
Backend del analizador de jornadas a partir de capturas de pantalla.

Fases por trabajo:
  1. PREPROCESO (local, gratis): hash perceptual de cada captura para detectar
     tramos congelados/duplicados + hora de cada captura (nombre de archivo o
     fecha dentro del zip). Solo las capturas UNICAS se mandan a Mistral.
  2. DESCRIPCION (Mistral vision): una request por captura unica, concurrentes,
     con reintentos automaticos y checkpoint JSONL.
  3. SINTESIS (Mistral texto, 1 llamada): descripciones + rangos horarios ->
     JSON estructurado del reporte (horario, segmentos, KPIs, tarjetas, nota).
  4. RENDER (local): Jinja2 rellena la plantilla del reporte con ese JSON.
     Los porcentajes de la linea de tiempo los calcula Python, no el LLM.

Requisitos:
    pip install fastapi uvicorn mistralai python-dotenv pillow jinja2 python-multipart

Ejecutar:
    uvicorn app:app --reload --port 8000
"""

import asyncio
import base64
import io
import json
import os
import re
import shutil
import time
import uuid
import zipfile
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup, escape
from mistralai.client import Mistral
from PIL import Image

# ----------------- Configuracion -----------------
BASE = Path(__file__).parent
DIR_TRABAJOS = BASE / "trabajos"
DIR_PLANTILLAS = BASE / "plantillas"
PLANTILLA_ACTIVA = DIR_PLANTILLAS / "reporte.html.j2"
MODELO_VISION = "mistral-large-latest"
MODELO_TEXTO = "mistral-large-latest"
CONCURRENCIA = 10
MAX_REINTENTOS = 5      
MAX_PASADAS = 10      
MAX_LADO_PX = 1024
UMBRAL_HASH = 10       
EXTENSIONES = {".jpg", ".jpeg", ".png", ".webp"}

PROMPT_IMAGEN = (
    "Es una captura de pantalla de una sesion de trabajo. En maximo 2 oraciones "
    "indica: que aplicacion o pagina se ve y que actividad se esta realizando. "
    "Menciona nombres, titulos o datos clave visibles."
)

load_dotenv(dotenv_path=BASE / ".env")
api_key = os.environ.get("MISTRAL_API_KEY_PAGE")
if not api_key:
    raise ValueError("No se encontro MISTRAL_API_KEY_PAGE en el .env")

client = Mistral(api_key=api_key)
app = FastAPI(title="Analizador de jornadas")
DIR_TRABAJOS.mkdir(exist_ok=True)

jinja = Environment(
    loader=FileSystemLoader(DIR_PLANTILLAS),
    autoescape=select_autoescape(["html", "j2"]),
)


def filtro_neg(texto: str) -> Markup:
    """Escapa el texto y convierte **negritas** y `mono` en HTML seguro."""
    s = str(escape(texto or ""))
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r'<span class="mono">\1</span>', s)
    return Markup(s)


jinja.filters["neg"] = filtro_neg

trabajos: dict[str, dict] = {}  


def rehidratar_trabajos():
    """Al arrancar, reconstruye la lista de trabajos desde el disco para que
    reiniciar el servidor no pierda nada."""
    for job_dir in sorted(DIR_TRABAJOS.iterdir(),
                          key=lambda p: p.stat().st_mtime, reverse=True):
        if not job_dir.is_dir() or not (job_dir / "imagenes").is_dir():
            continue
        capturas = sum(1 for p in (job_dir / "imagenes").iterdir()
                       if p.suffix.lower() in EXTENSIONES)
        if capturas == 0:
            continue
        hechas = cargar_resultados(job_dir)
        pre_path = job_dir / "preproceso.json"
        if pre_path.exists():
            try:
                tramos = json.loads(pre_path.read_text(encoding="utf-8"))["tramos"]
                total = len(tramos)
                procesadas = sum(1 for tr in tramos if tr["representante"] in hechas)
                estado = "completado" if total and procesadas >= total else "interrumpido"
            except (json.JSONDecodeError, KeyError):
                total, procesadas, estado = capturas, len(hechas), "interrumpido"
        else:
            total, procesadas, estado = capturas, 0, "listo"
        trabajos[job_dir.name] = {
            "estado": estado, "capturas": capturas, "total": total,
            "procesadas": procesadas, "reintentos": 0,
            "max_reintentos": MAX_PASADAS, "pendientes": 0, "error": None,
            "creado": datetime.fromtimestamp(job_dir.stat().st_mtime)
                              .strftime("%d %b %H:%M"),
            "reporte_generado": (job_dir / "datos_reporte.json").exists(),
        }


def orden_natural(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def imagen_a_data_url(path: Path) -> str:
    img = Image.open(path).convert("RGB")
    if max(img.size) > MAX_LADO_PX:
        img.thumbnail((MAX_LADO_PX, MAX_LADO_PX), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def dhash(path: Path, size: int = 16) -> int:
    """Hash perceptual por gradiente: robusto a compresion y ruido leve."""
    img = Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(img.getdata())
    bits = 0
    for f in range(size):
        for c in range(size):
            bits = (bits << 1) | (px[f * (size + 1) + c] > px[f * (size + 1) + c + 1])
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


RE_FECHAHORA = re.compile(
    r"(20\d{2})[-_.]?(\d{2})[-_.]?(\d{2})[-_ T]?(\d{2})[-_.:]?(\d{2})[-_.:]?(\d{2})")
RE_EPOCH = re.compile(r"(?<!\d)(1[5-9]\d{8}|2[0-2]\d{8})(?!\d)")
RE_HORA_INICIO = re.compile(r"^(\d{2})(\d{2})(\d{2})(?:\D|$)")


def extraer_hora(path: Path) -> datetime | None:
    """Hora de la captura, en orden de confianza: fecha+hora completa en el
    nombre; HHMMSS al inicio del nombre (la fecha se toma del mtime, que al
    descomprimir se fija con la fecha interna del zip); epoch en el nombre;
    o el propio mtime."""
    m = RE_FECHAHORA.search(path.stem)
    if m:
        try:
            return datetime(*map(int, m.groups()))
        except ValueError:
            pass
    m = RE_HORA_INICIO.match(path.stem)
    if m:
        h, mi, s = map(int, m.groups())
        if h < 24 and mi < 60 and s < 60:
            try:
                fecha = datetime.fromtimestamp(path.stat().st_mtime).date()
            except OSError:
                fecha = datetime.now().date()
            return datetime.combine(fecha, dtime(h, mi, s))
    m = RE_EPOCH.search(path.stem)
    if m:
        return datetime.fromtimestamp(int(m.group(1)))
    try:
        return datetime.fromtimestamp(path.stat().st_mtime)
    except OSError:
        return None


def cargar_resultados(job_dir: Path) -> dict[str, str]:
    hechas = {}
    jsonl = job_dir / "resultados.jsonl"
    if jsonl.exists():
        for linea in jsonl.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(linea)
                hechas[d["archivo"]] = d["descripcion"]
            except (json.JSONDecodeError, KeyError):
                continue
    return hechas


def hhmm(dt: datetime | None) -> str:
    return dt.strftime("%H:%M") if dt else ""


def preprocesar(job_dir: Path) -> dict:
    """Agrupa capturas consecutivas casi identicas en 'tramos' y calcula las
    estadisticas exactas de la jornada. Guarda todo en preproceso.json. Solo
    el representante de cada tramo se manda a Mistral."""
    imagenes = sorted(
        (p for p in (job_dir / "imagenes").iterdir() if p.suffix.lower() in EXTENSIONES),
        key=orden_natural,
    )
    horas, prev = [], None
    for p in imagenes:
        ts = extraer_hora(p)
        if ts and prev and ts < prev - timedelta(hours=12):
            ts += timedelta(days=1)
        horas.append(ts)
        prev = ts or prev

    tramos, hash_prev = [], None
    for p, ts in zip(imagenes, horas):
        h = dhash(p)
        if hash_prev is not None and hamming(h, hash_prev) <= UMBRAL_HASH:
            t = tramos[-1]
            t["n"] += 1
            t["fin"] = ts.isoformat() if ts else t["fin"]
        else:
            tramos.append({
                "representante": p.name, "n": 1,
                "inicio": ts.isoformat() if ts else None,
                "fin": ts.isoformat() if ts else None,
            })
        hash_prev = h

    con_hora = [ts for ts in horas if ts]
    stats = {"total_capturas": len(imagenes), "tramos_unicos": len(tramos)}
    if len(con_hora) >= 2:
        lapso = (con_hora[-1] - con_hora[0]).total_seconds()
        stats.update(
            primera=con_hora[0].strftime("%H:%M:%S"),
            ultima=con_hora[-1].strftime("%H:%M:%S"),
            lapso_legible=f"{int(lapso // 3600)} h {int(lapso % 3600 // 60):02d} m",
            intervalo_medio_s=round(lapso / max(len(con_hora) - 1, 1)),
            fecha=con_hora[0].strftime("%Y-%m-%d"),
        )

    datos = {"tramos": tramos, "stats": stats}
    (job_dir / "preproceso.json").write_text(
        json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")
    return datos

async def describir(path: Path, sem: asyncio.Semaphore) -> str:
    data_url = await asyncio.to_thread(imagen_a_data_url, path)
    async with sem:
        for intento in range(MAX_REINTENTOS):
            try:
                resp = await client.chat.complete_async(
                    model=MODELO_VISION,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": PROMPT_IMAGEN},
                            {"type": "image_url", "image_url": data_url},
                        ],
                    }],
                    temperature=0.2,
                    max_tokens=150,
                )
                return resp.choices[0].message.content
            except Exception:
                await asyncio.sleep(2 ** intento)
    raise RuntimeError(f"Agotados los reintentos para {path.name}")


async def analizar_trabajo(job_id: str):
    t = trabajos[job_id]
    job_dir = DIR_TRABAJOS / job_id
    try:
        t["estado"] = "preprocesando"
        pre = await asyncio.to_thread(preprocesar, job_dir)
        tramos = pre["tramos"]
    except Exception as e:
        t.update(estado="error", error=f"Fallo el preproceso: {e}")
        return

    hechas = cargar_resultados(job_dir)
    representantes = [job_dir / "imagenes" / tr["representante"] for tr in tramos]
    capturas = sum(tr["n"] for tr in tramos)
    t.update(estado="analizando", capturas=capturas, total=len(representantes),
             procesadas=sum(1 for p in representantes if p.name in hechas),
             reintentos=0, max_reintentos=MAX_PASADAS, pendientes=0, error=None)

    sem = asyncio.Semaphore(CONCURRENCIA)
    lock = asyncio.Lock()
    salida = (job_dir / "resultados.jsonl").open("a", encoding="utf-8")

    async def tarea(path: Path):
        try:
            desc = await describir(path, sem)
        except Exception:
            return path
        async with lock:
            salida.write(json.dumps(
                {"archivo": path.name, "descripcion": desc}, ensure_ascii=False) + "\n")
            salida.flush()
            t["procesadas"] += 1
        return None

    pendientes = [p for p in representantes if p.name not in hechas]
    try:
        pasada = 0
        while pendientes:
            resultados = await asyncio.gather(*(tarea(p) for p in pendientes))
            pendientes = [p for p in resultados if p is not None]
            t["pendientes"] = len(pendientes)
            if not pendientes:
                break
            pasada += 1
            if pasada > MAX_PASADAS:
                t.update(estado="error", error=(
                    f"{len(pendientes)} capturas siguieron fallando tras "
                    f"{MAX_PASADAS} reintentos automaticos"))
                return
            t.update(reintentos=pasada, estado="reintentando")
            await asyncio.sleep(min(120, 10 * pasada))
            t["estado"] = "analizando"
        t["estado"] = "completado"
    except Exception as e:
        t.update(estado="error", error=str(e))
    finally:
        salida.close()

ESQUEMA = """{
  "persona": "nombre de la persona o equipo analizado (si no consta, 'Sesion analizada')",
  "subtitulo": "una linea: que hizo, cuantas capturas, contexto",
  "fecha": "fecha legible de la jornada, ej. 'Sabado 13 jun 2026' (si no consta, deducela o pon 'Jornada analizada')",
  "resumen_meta": ["linea corta tipo '969 capturas · intervalo = 52 s'", "linea 'HH:MM -> HH:MM'"],
  "rol": "rol o contexto de la persona; usa **negritas** para lo importante",
  "clave": "el hallazgo principal de la jornada en 2-4 oraciones; usa **negritas**",
  "horario": [ 4 objetos {"etiqueta": "...", "valor": "HH:MM o rango", "detalle": "..."} con los hitos de la jornada ],
  "segmentos": [ objetos {"tipo": "activo"|"inactivo", "inicio": "HH:MM", "fin": "HH:MM", "etiqueta": "nombre corto de la actividad, 2-4 palabras"} que cubran la jornada; un segmento por cada actividad distinta ],
  "kpis": [ 3 objetos {"tipo": "neutro"|"activo"|"inactivo", "etiqueta": "...", "valor": "...", "detalle": "..."} ],
  "tarjetas": [ 2-5 objetos {"titulo": "actividad", "tiempo": "~1 h 50 m", "tiempo_detalle": "contexto corto", "porcentaje": 0-100 relativo a la actividad mayor, "puntos": ["vineta con **negritas** y `datos`", ...]} ],
  "nota": "como se obtuvo el analisis, en 2-4 oraciones con **negritas**"
}"""


async def sintetizar(job_dir: Path) -> dict:
    pre = json.loads((job_dir / "preproceso.json").read_text(encoding="utf-8"))
    tramos, stats = pre["tramos"], pre["stats"]
    desc = cargar_resultados(job_dir)

    def hms(iso):
        return datetime.fromisoformat(iso).strftime("%H:%M:%S") if iso else "?"

    lineas = []
    for tr in tramos:
        ini, fin = hms(tr["inicio"]), hms(tr["fin"])
        rango = ini if ini == fin else f"{ini}-{fin}"
        d = desc.get(tr["representante"], "(sin descripcion)")
        extra = " [pantalla SIN CAMBIOS durante todo el tramo]" if tr["n"] > 3 else ""
        lineas.append(f"{rango} · {tr['n']} capturas{extra}: {d}")

    bloque_stats = (
        "DATOS EXACTOS medidos localmente (usalos tal cual en resumen_meta, "
        "horario y KPIs; NO los recalcules):\n"
        f"- total de capturas: {stats.get('total_capturas')}\n"
        f"- fecha: {stats.get('fecha', 'desconocida')}\n"
        f"- primera captura: {stats.get('primera', '?')}\n"
        f"- ultima captura: {stats.get('ultima', '?')}\n"
        f"- lapso total: {stats.get('lapso_legible', '?')}\n"
        f"- intervalo medio entre capturas: {stats.get('intervalo_medio_s', '?')} s\n"
    )
    prompt = (
        "Analizaste una jornada mediante capturas de pantalla.\n\n" + bloque_stats +
        "\nCada linea siguiente es un tramo: rango horario, numero de capturas "
        "(tramos largos 'SIN CAMBIOS' significan equipo encendido sin uso) y "
        "descripcion de lo visible:\n\n"
        + "\n".join(lineas) +
        "\n\nGenera el JSON del reporte de jornada. Responde SOLO con un JSON "
        "valido, sin backticks ni texto extra, exactamente con este esquema:\n"
        + ESQUEMA
    )
    resp = await client.chat.complete_async(
        model=MODELO_TEXTO,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=3000,
        response_format={"type": "json_object"},
    )
    crudo = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.choices[0].message.content.strip())
    datos = json.loads(crudo)
    (job_dir / "datos_reporte.json").write_text(
        json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")
    return datos


def a_minutos(txt: str) -> float:
    """'HH:MM' o 'HH:MM:SS' -> minutos (float)."""
    partes = [int(x) for x in str(txt).strip().split(":")]
    h, m = partes[0], partes[1]
    s = partes[2] if len(partes) > 2 else 0
    return h * 60 + m + s / 60


def derivar_layout(datos: dict, stats: dict | None = None) -> dict:
    """Calcula en Python lo que el LLM no debe calcular: el eje temporal (de
    las horas REALES de las capturas), las marcas del eje con paso adaptativo
    y los porcentajes left/width de cada segmento."""
    a = b = None
    if stats and stats.get("primera") and stats.get("ultima"):
        a, b = a_minutos(stats["primera"]), a_minutos(stats["ultima"])
    else:
        tiempos = []
        for s in datos.get("segmentos", []):
            try:
                tiempos += [a_minutos(s["inicio"]), a_minutos(s["fin"])]
            except (KeyError, ValueError):
                pass
        if tiempos:
            a, b = min(tiempos), max(tiempos)
    if a is None:
        a, b = 0, 24 * 60
    if b <= a:  # cruce de medianoche
        b += 24 * 60
    ini = int(a // 60) * 60
    fin = int(-(-b // 60)) * 60
    if fin <= ini:
        fin = ini + 60
    span = fin - ini
    for paso in (15, 30, 60, 120, 180, 240, 360):
        if span / paso <= 7:
            break

    ticks, m = [], ini
    while m < fin:
        ticks.append({"left": round((m - ini) / span * 100, 1),
                      "txt": f"{(m // 60) % 24:02d}:{m % 60:02d}"})
        m += paso
    ticks.append({"left": 99.9, "txt": f"{(fin // 60) % 24:02d}:{fin % 60:02d}"})
    datos["ticks"] = ticks
    def fmt(minutos: float) -> str:
        return f"{int(minutos // 60) % 24:02d}:{int(minutos % 60):02d}"
    for s in datos.get("segmentos", []):
        try:
            sa, sb = a_minutos(s["inicio"]), a_minutos(s["fin"])
            if sa < ini - 720: 
                sa += 24 * 60
            if sb < sa:
                sb += 24 * 60
            left = max((sa - ini) / span * 100, 0)
            width = max((sb - sa) / span * 100, 0.3)
            s["left"] = round(min(left, 99.5), 1)
            s["width"] = round(min(width, 100 - s["left"]), 1)
            s["horas"] = f"{fmt(sa)}–{fmt(sb)}"
            etiqueta = (s.get("etiqueta") or "").strip()
            s["etiqueta"] = etiqueta
            s["mostrar_tag"] = bool(etiqueta) and \
                s["width"] * 10 >= len(etiqueta) * 6 + 16
        except (KeyError, ValueError):
            s.update(left=0, width=0, horas="", mostrar_tag=False)
    return datos


DATOS_EJEMPLO = {
    "persona": "Persona de prueba", "subtitulo": "Sub de prueba",
    "fecha": "Lunes 1 ene 2026", "resumen_meta": ["10 capturas", "09:00 -> 10:00"],
    "rol": "Rol con **negrita**", "clave": "Hallazgo **clave** de prueba.",
    "horario": [{"etiqueta": "Inicio", "valor": "09:00", "detalle": "x"}] * 4,
    "segmentos": [{"tipo": "activo", "inicio": "09:00", "fin": "09:30", "etiqueta": "demo"}],
    "kpis": [{"tipo": "neutro", "etiqueta": "Lapso", "valor": "1 h", "detalle": "x"},
             {"tipo": "activo", "etiqueta": "Activo", "valor": "30 m", "detalle": "x"},
             {"tipo": "inactivo", "etiqueta": "Sin uso", "valor": "30 m", "detalle": "x"}],
    "tarjetas": [{"titulo": "Prueba", "tiempo": "~30 m", "tiempo_detalle": "x",
                  "porcentaje": 100, "puntos": ["Punto con **negrita** y `mono`"]}],
    "nota": "Nota de **prueba**.",
}

@app.get("/api/trabajos")
async def listar_trabajos():
    return [{"job_id": j, **t} for j, t in trabajos.items()]

@app.post("/api/trabajos")
async def subir_zip(archivo: UploadFile = File(...)):
    if not archivo.filename.lower().endswith(".zip"):
        raise HTTPException(400, "El archivo debe ser un .zip")

    job_id = uuid.uuid4().hex[:12]
    dir_imagenes = DIR_TRABAJOS / job_id / "imagenes"
    dir_imagenes.mkdir(parents=True)

    contenido = await archivo.read()
    extraidas = 0
    try:
        with zipfile.ZipFile(io.BytesIO(contenido)) as zf:
            for info in zf.infolist():
                nombre = Path(info.filename).name
                if info.is_dir() or nombre.startswith(".") \
                        or Path(nombre).suffix.lower() not in EXTENSIONES:
                    continue
                destino = dir_imagenes / nombre
                destino.write_bytes(zf.read(info))
                try:
                    ts = time.mktime(datetime(*info.date_time).timetuple())
                    os.utime(destino, (ts, ts))
                except (ValueError, OverflowError, OSError):
                    pass
                extraidas += 1
    except zipfile.BadZipFile:
        shutil.rmtree(DIR_TRABAJOS / job_id, ignore_errors=True)
        raise HTTPException(400, "El zip esta corrupto o no es valido")

    if extraidas == 0:
        shutil.rmtree(DIR_TRABAJOS / job_id, ignore_errors=True)
        raise HTTPException(400, "El zip no contiene imagenes (.jpg, .jpeg, .png, .webp)")

    trabajos[job_id] = {"estado": "listo", "capturas": extraidas, "total": extraidas,
                        "procesadas": 0, "reintentos": 0, "max_reintentos": MAX_PASADAS,
                        "pendientes": 0, "error": None,
                        "creado": datetime.now().strftime("%d %b %H:%M"),
                        "reporte_generado": False}
    return {"job_id": job_id, "imagenes": extraidas}


@app.post("/api/trabajos/{job_id}/analizar")
async def iniciar_analisis(job_id: str):
    t = trabajos.get(job_id)
    if not t:
        raise HTTPException(404, "Trabajo no encontrado")
    if t["estado"] in ("preprocesando", "analizando", "reintentando"):
        raise HTTPException(409, "El analisis ya esta en curso")
    asyncio.create_task(analizar_trabajo(job_id))
    return {"job_id": job_id, "estado": "preprocesando"}


@app.get("/api/trabajos/{job_id}")
async def estado(job_id: str):
    t = trabajos.get(job_id)
    if not t:
        raise HTTPException(404, "Trabajo no encontrado")
    return t


@app.get("/api/trabajos/{job_id}/reporte", response_class=HTMLResponse)
async def reporte(job_id: str, regenerar: bool = False):
    job_dir = DIR_TRABAJOS / job_id
    if not (job_dir / "resultados.jsonl").exists():
        raise HTTPException(404, "No hay resultados para este trabajo")

    cache = job_dir / "datos_reporte.json"
    if cache.exists() and not regenerar:
        datos = json.loads(cache.read_text(encoding="utf-8"))
    else:
        try:
            datos = await sintetizar(job_dir)
        except json.JSONDecodeError:
            raise HTTPException(502, "La sintesis devolvio un JSON invalido; "
                                     "reintenta con ?regenerar=1")
    stats = None
    pre_path = job_dir / "preproceso.json"
    if pre_path.exists():
        try:
            stats = json.loads(pre_path.read_text(encoding="utf-8")).get("stats")
        except json.JSONDecodeError:
            pass
    datos = derivar_layout(datos, stats)
    if job_id in trabajos:
        trabajos[job_id]["reporte_generado"] = True
    plantilla = jinja.get_template(PLANTILLA_ACTIVA.name)
    html = plantilla.render(**datos)
    (job_dir / "reporte.html").write_text(html, encoding="utf-8")
    return HTMLResponse(html)


@app.get("/api/trabajos/{job_id}/imagen/{nombre}")
async def imagen(job_id: str, nombre: str):
    ruta = DIR_TRABAJOS / job_id / "imagenes" / Path(nombre).name
    if not ruta.exists():
        raise HTTPException(404, "Imagen no encontrada")
    return FileResponse(ruta)


@app.post("/api/plantilla")
async def convertir_plantilla(archivo: UploadFile = File(...)):
    """Recibe una plantilla HTML nueva y usa Mistral UNA VEZ para convertirla
    en Jinja2 sobre el mismo esquema de datos. Luego todo se renderiza local."""
    html_ejemplo = (await archivo.read()).decode("utf-8", errors="replace")
    prompt = (
        "Convierte el siguiente HTML de ejemplo en una plantilla Jinja2 que se "
        "renderiza con este esquema de datos:\n" + ESQUEMA + "\n\n"
        "Campos derivados disponibles: cada segmento trae ademas left y width "
        "(porcentajes float), horas ('HH:MM-HH:MM'), mostrar_tag (bool: si la "
        "etiqueta cabe dentro del fragmento) y existe la lista ticks "
        "[{left, txt}] para el eje.\n"
        "Reglas estrictas:\n"
        "1. NO cambies el diseno, estilos ni estructura visual del ejemplo.\n"
        "2. Sustituye los contenidos de ejemplo por las variables del esquema, "
        "usando {% for %} en las secciones repetidas (horario, segmentos, kpis, "
        "tarjetas, ticks, puntos de cada tarjeta).\n"
        "3. Los campos de texto enriquecido (rol, clave, nota, puntos) deben "
        "renderizarse con el filtro |neg, ej: {{ rol|neg }}.\n"
        "4. Responde SOLO con el HTML de la plantilla, sin explicaciones ni "
        "backticks.\n\nHTML de ejemplo:\n" + html_ejemplo
    )
    resp = await client.chat.complete_async(
        model=MODELO_TEXTO,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=12000,
    )
    plantilla_j2 = re.sub(r"^```(?:html|jinja2?)?\s*|\s*```$", "",
                          resp.choices[0].message.content.strip())
    try:
        tpl = jinja.from_string(plantilla_j2)
        tpl.environment.filters["neg"] = filtro_neg
        tpl.render(**derivar_layout(json.loads(json.dumps(DATOS_EJEMPLO))))
    except Exception as e:
        raise HTTPException(422, f"La plantilla generada no es valida: {e}. Reintenta.")

    PLANTILLA_ACTIVA.write_text(plantilla_j2, encoding="utf-8")
    jinja.cache.clear()
    return JSONResponse({"ok": True, "mensaje": "Plantilla convertida y activada",
                         "vista_previa": plantilla_j2[:800]})


from fastapi.staticfiles import StaticFiles  # noqa: E402
rehidratar_trabajos()

app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")
