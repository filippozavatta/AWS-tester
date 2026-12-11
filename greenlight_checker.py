from datetime import datetime
from isaac_s3_reader import S3Reader
from dotenv import load_dotenv
import os
import numpy as np
import json
import logging
import math
from config import CONFIG, path


class WindowFilter(logging.Filter):
    """Inietta in ogni record la finestra temporale dei dati analizzati."""
    window = "-"

    def filter(self, record):
        record.window = self.window
        return True


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(window)s] %(levelname)-7s %(message)s",
    handlers=[
        logging.FileHandler(path("log_file"), encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
for _h in logging.getLogger().handlers:
    _h.addFilter(WindowFilter())

log = logging.getLogger(__name__)


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

FS = CONFIG["analysis"]["fs"]                       # frequenza di campionamento attesa [Hz]
GAP_TOLERANCE_MS = CONFIG["analysis"]["gap_tolerance_ms"]              # scarto ammesso di un gap da 1/FS [ms]
MAX_ANOMALOUS_GAPS_PCT = CONFIG["analysis"]["max_anomalous_gaps_pct"]  # quota massima di gap anomali [%]

with open(path("range_fisici"), encoding="utf-8") as fh:
    range_fisici = json.load(fh)

load_dotenv(path("env_file"))

os.makedirs(path("output_dir"), exist_ok=True)


def unpack_sensors(group):
    """{sensor_id: {channel: value}} -> [value, ...]"""
    return [v for channels in (group or {}).values() for v in channels.values()]


def counts_to_dict(values, counts, fmt=lambda v: str(int(v))):
    """np.unique_counts -> dict serializzabile in JSON (chiavi str, valori int)"""
    return {fmt(v): int(c) for v, c in zip(values, counts)}


class OutOfRange:
    """Aggrega i valori fuori range (o NaN) per chiave: nel log va un riepilogo, non una riga per campione."""

    def __init__(self):
        self.stats = {}

    def check(self, key, value, lo, hi, t):
        """True se il valore e' NaN o fuori [lo, hi]. None (campo non inviato dal PLC) e campi senza range sono ignorati."""
        if lo is None and hi is None:
            return False
        if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
            return False

        if math.isnan(value):
            kind = "NaN"
        elif lo is not None and value < lo:
            kind = f"sotto il minimo ammesso ({lo})"
        elif hi is not None and value > hi:
            kind = f"sopra il massimo ammesso ({hi})"
        else:
            return False

        s = self.stats.get((key, kind))
        if s is None:
            s = self.stats[(key, kind)] = {"n": 0, "min": value, "max": value, "first": t, "last": t}
        s["n"] += 1
        s["min"], s["max"] = min(s["min"], value), max(s["max"], value)
        s["first"], s["last"] = min(s["first"], t), max(s["last"], t)
        return True

    def log_summary(self, table):
        for (key, kind), s in self.stats.items():
            observed = "" if kind == "NaN" else f", osservati da {s['min']} a {s['max']}"
            log.info(f"[{table}] {key}: {s['n']} valori {kind}{observed} (tra {s['first']} e {s['last']})")


def check_timestamps(times, label, rec):
    """Controlla che i timestamp siano spaziati di 1/FS: numero di campioni corretto e
    al massimo MAX_ANOMALOUS_GAPS_PCT % di gap fuori da 1/FS +- GAP_TOLERANCE_MS.
    Scrive i risultati in rec e ritorna True se il controllo e' superato."""

    gaps = np.array([d.total_seconds() for d in np.diff(times)])
    expected = round((times[-1] - times[0]).total_seconds() * FS) if len(times) >= 2 else 0

    values, counts = np.unique_counts(np.round(gaps, 6))
    rec['time_gaps_ms'] = counts_to_dict(values, counts, fmt=lambda v: f"{v*1000:.3f}")
    for value, count in zip(values, counts):
        log.info(f"Gap temporale {label} di {value * 1000:.3f} ms: {count} occorrenze")

    anomalous = np.abs(gaps - 1/FS) > GAP_TOLERANCE_MS / 1000
    n_anomalous = int(anomalous.sum())
    pct_anomalous = 100 * n_anomalous / len(gaps) if len(gaps) > 0 else None

    max_logged = 10
    for i in np.flatnonzero(anomalous)[:max_logged]:
        log.info(f"[{times[i+1]}] Gap temporale {label} anomalo: {gaps[i]*1000:.3f} ms "
                 f"(atteso {1000/FS:.3f} ± {GAP_TOLERANCE_MS} ms)")
    if n_anomalous > max_logged:
        log.info(f"... e altri {n_anomalous - max_logged} gap temporali {label} anomali")

    rec['media_hz'] = float(1/np.mean(gaps)) if len(gaps) > 0 else None
    rec['n_timestamps'] = len(gaps)
    rec['n_timestamps_expected'] = expected
    rec['n_gaps_anomalous'] = n_anomalous
    rec['pct_gaps_anomalous'] = pct_anomalous

    if len(gaps) == 0:
        log.info(f"Dati insufficienti per il controllo dei timestamp {label} ({len(times)} righe). "
                 f"Controllo NON superato ❌")
        passed = False
    elif len(gaps) != expected:
        log.info(f"Numero di timestamp {label} non corretto: {len(gaps)} rilevati, {expected} attesi. "
                 f"Controllo NON superato ❌")
        passed = False
    elif pct_anomalous > MAX_ANOMALOUS_GAPS_PCT:
        log.info(f"Troppi gap temporali {label} anomali: {n_anomalous} su {len(gaps)} ({pct_anomalous:.3f}%, "
                 f"massimo {MAX_ANOMALOUS_GAPS_PCT}%). Controllo NON superato ❌")
        passed = False
    else:
        log.info(f"Timestamp {label} regolari: {n_anomalous} gap anomali su {len(gaps)} ({pct_anomalous:.3f}%, "
                 f"massimo {MAX_ANOMALOUS_GAPS_PCT}%). Controllo superato ✅")
        passed = True

    rec['check_timestamp'] = passed
    return passed


def analyze(start_time_input,end_time_input,plant):

    not_passed = False

    reader = S3Reader(
        env="internal",
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
    )

    from_dt = start_time_input
    to_dt = end_time_input

    WindowFilter.window = f"{plant} {from_dt:%Y-%m-%d %H:%M:%S} -> {to_dt:%H:%M:%S}"

    machines = reader.read_diagnostic_machines(
        building_id=plant,
        from_dt=from_dt,
        to_dt=to_dt,
    )

    sensors = reader.read_sensors(
        building_id=plant,
        from_dt=from_dt,
        to_dt=to_dt,
    )

    batteries = reader.read_batteries(
        building_id=plant,
        from_dt=from_dt,
        to_dt=to_dt
    )

    record = {
        "plant": plant,
        "executed_at": datetime.now().isoformat(),
        "window_from": from_dt.isoformat(),
        "window_to": to_dt.isoformat(),
        "status": None,
        "machines": {},
        "sensors": {},
    }

    # MACHINES
    machines = sorted(machines, key=lambda m: (m.plc_time, m.machine))

    machines_ranges = range_fisici.get("diagnostic_machines")

    log.info("===== Controlli tabella MACHINES =====")
    counter = []
    datetimes_machine_0 = []

    n_values = 0
    oor_machines = OutOfRange()

    for m in machines:
        counter.append(m.counter)
        if m.machine == 0:
            datetimes_machine_0.append(m.plc_time)

        # check valori nei loro range fisici

        for field, value in m:

            lo = machines_ranges.get(field + "_min")
            hi = machines_ranges.get(field + "_max")

            if oor_machines.check(f"machine {m.machine} {field}", value, lo, hi, m.plc_time):
                not_passed = True
                n_values += 1

    oor_machines.log_summary("machines")

    record['machines']['rows'] = len(machines)
    record['machines']['data_from'], record['machines']['data_to'] = (machines[0].plc_time.isoformat(), machines[-1].plc_time.isoformat()) if machines else (None, None)
    record['machines']['check_ranges'] = (n_values == 0)
    record['machines']['n_values_oor'] = n_values

        # buchi counter

    gaps_counter = np.diff(counter)

    gaps_count_values = np.unique_counts(gaps_counter)

    record['machines']['counter_gaps'] = counts_to_dict(
        gaps_count_values.values, gaps_count_values.counts
    )

    for value, count in zip(gaps_count_values.values, gaps_count_values.counts):
        log.info(f"Gap counter = {value}: {count} occorrenze")

    if len(gaps_counter) == 0:
        log.info(f"Dati insufficienti per il controllo del counter delle macchine ({len(machines)} righe). "
                 f"Controllo NON superato \u274c")
        not_passed = True
        record['machines']['check_counter'] = False
    elif not np.all(gaps_counter == 1):
        log.info("Rilevati buchi nel counter delle macchine. Controllo NON superato \u274c")
        for i, gap in enumerate(gaps_counter):
            if gap != 1:
                m = machines[i+1]
                log.info(f"[{m.plc_time}] [machine {m.machine}] Salto nel counter: "
                         f"{counter[i]} -> {counter[i+1]} (gap = {gap})")
        not_passed = True
        record['machines']['check_counter'] = False
    else:
        log.info("Nessun buco nel counter delle macchine. Controllo superato \u2705")
        record['machines']['check_counter'] = True

    # timestamps (machine 0)
    if not check_timestamps(datetimes_machine_0, "delle macchine (machine 0)", record['machines']):
        not_passed = True


    # SENSORS
    sensors = sorted(sensors, key=lambda m: (m.plc_time))

    sensors_ranges = range_fisici.get("sensors")

    log.info("===== Controlli tabella SENSORS =====")

    counter_sensor = []
    datetimes_sensors = []

    n_values_sensor = 0
    oor_sensors = OutOfRange()

    for sensor in sensors:

        counter_sensor.append(sensor.counter)
        datetimes_sensors.append(sensor.plc_time)

        lo = sensors_ranges.get("min_sensor")
        hi = sensors_ranges.get("max_sensor")

        for group in (sensor.ground, sensor.roof, sensor.mon):
            for value in unpack_sensors(group):

                if oor_sensors.check("valore sensore", value, lo, hi, sensor.plc_time):
                    not_passed = True
                    n_values_sensor += 1

        # wind ha forma {grandezza: valore} (es. {'mag': 3.2, 'dir': 184.0}), con range propri
        for quantity, value in sensor.wind.items():

            if oor_sensors.check(f"wind {quantity}", value,
                                 sensors_ranges.get(f"wind_{quantity}_min"),
                                 sensors_ranges.get(f"wind_{quantity}_max"),
                                 sensor.plc_time):
                not_passed = True
                n_values_sensor += 1

    oor_sensors.log_summary("sensors")

    record['sensors']['rows'] = len(sensors)
    record['sensors']['data_from'], record['sensors']['data_to'] = (sensors[0].plc_time.isoformat(), sensors[-1].plc_time.isoformat()) if sensors else (None, None)
    record['sensors']['check_ranges'] = (n_values_sensor == 0)
    record['sensors']['n_values_oor'] = n_values_sensor

    # buchi counter
    gaps_counter_sensor = np.diff(counter_sensor)

    gaps_count_values = np.unique_counts(gaps_counter_sensor)

    record['sensors']['counter_gaps'] = counts_to_dict(
        gaps_count_values.values, gaps_count_values.counts
    )

    for value, count in zip(gaps_count_values.values, gaps_count_values.counts):
        log.info(f"Gap counter sensori = {value}: {count} occorrenze")

    if len(gaps_counter_sensor) == 0:
        log.info(f"Dati insufficienti per il controllo del counter dei sensori ({len(sensors)} righe). "
                 f"Controllo NON superato ❌")
        not_passed = True
        record['sensors']['check_counter'] = False
    elif not np.all(gaps_counter_sensor == 1):
        log.info("Rilevati buchi nel counter dei sensori. Controllo NON superato \u274c")
        for i, gap in enumerate(gaps_counter_sensor):
            if gap != 1:
                s = sensors[i+1]
                log.info(f"[{s.plc_time}] Salto nel counter sensori: "
                         f"{counter_sensor[i]} -> {counter_sensor[i+1]} (gap = {gap})")
        not_passed = True
        record['sensors']['check_counter'] = False
    else:
        log.info("Nessun buco nel counter dei sensori. Controllo superato \u2705")
        record['sensors']['check_counter'] = True

    # timestamps
    if not check_timestamps(datetimes_sensors, "dei sensori", record['sensors']):
        not_passed = True


    # BATTERIES

    batteries_ranges = range_fisici['batteries']

    log.info("===== Controlli tabella BATTERIES =====")

    n_values_batt = 0
    not_passed_batt = False
    oor_batt = OutOfRange()

    for b in batteries:

        for field, array in b:

            if not isinstance(array, (list, tuple, np.ndarray)):
                continue

            lo = batteries_ranges.get(field + "_min")
            hi = batteries_ranges.get(field + "_max")

            for value in array:

                if oor_batt.check(f"machine {b.machine} string {b.string} {field}", value, lo, hi, b.plc_time):
                    not_passed_batt = True
                    n_values_batt += 1

    oor_batt.log_summary("batteries")

    if n_values_batt == 0:
        log.info("Tutti i valori delle batterie nei range fisici. Controllo superato \u2705")
    else:
        log.info(f"{n_values_batt} valori delle batterie fuori range. Controllo NON superato \u274c")

    record['batteries'] = {
        'rows': len(batteries),
        'data_from': min(b.plc_time for b in batteries).isoformat() if batteries else None,
        'data_to': max(b.plc_time for b in batteries).isoformat() if batteries else None,
        'check_ranges': (n_values_batt == 0),
        'n_values_oor': n_values_batt,
        'status': not not_passed_batt,
    }


    # scrittura record
    record['status'] = not (not_passed or not_passed_batt)

    append_jsonl(os.path.join(path("output_dir"), CONFIG["paths"]["jsonl_filename"].format(plant=plant)), record)

    log.info(f"Esito complessivo del run: {'OK' if record['status'] else 'FAIL'}")
    log.info(f"Esito batterie: {'OK' if record['batteries']['status'] else 'FAIL'}")