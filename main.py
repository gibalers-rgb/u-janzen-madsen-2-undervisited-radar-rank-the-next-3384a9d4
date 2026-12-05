#!/usr/bin/env python3
"""Undervisited Radar — cari game Roblox kecil yang bakal breakout.

Masukan: satu snapshot JSON berisi daftar game Roblox (total visits,
favorites, durasi sesi rata-rata, umur rilis, dan 14 hari visits harian).
Keluaran: peringkat maksimal 10 id game dengan visits di bawah 25.000
yang paling mungkin mencapai 100.000 visits dalam 30 hari ke depan.

Jalur grader: baca /input/<id>.in, tulis /output/<id>.out. Kalau /input
tidak ada, baca stdin dan tulis stdout. Untuk tes lokal, panggil
``main.py <input> [output]``.

Cara kerja, dikalibrasi dari 12 snapshot latih di kit:

1.  Rezim minggu. Game mapan (visits >= 25.000) dipakai sebagai
    barometer platform: median rasio visits 7 hari terakhir terhadap
    7 hari sebelumnya, dicampur rasio 3 hari terakhir terhadap 4 hari
    tengahnya. Drift di bawah 0.905 berarti minggu tanpa breakout
    (jawab list kosong); 0.985 ke bawah berarti quiet (2 pick);
    1.08 ke bawah berarti normal (6 pick); di atasnya viral (10 pick).
2.  Bersihkan deret tiap game. Lonjakan satu hari di atas 3x yang
    lalu padam dipotong di titik lompatannya; nilai terbesar yang
    jauh di atas runner-up di-winsorize ke 2.5x nilai kedua.
3.  Ukur tren. Regresi log-linear berbobot recency (bobot 0.80 per
    hari ke belakang) pada deret bersih, lalu di-shrink dengan
    faktor n/(n+2): riwayat 1-2 hari terlalu berisik untuk dipercaya
    penuh, dan game semuda itu kena penalti skor 1.5.
4.  Proyeksi. Level 3 hari terakhir dikompound 30 hari dengan laju
    teredam (slope terukur x 0.62, peluruhan 0.96 per hari, plus
    pengaruh drift platform), lalu dibandingkan dengan sisa visits
    menuju 100.000, dikoreksi staying power (favorites + sesi) dan
    penalti fade bila puncak game sudah lewat.

Python 3.13, standard library saja, deterministik, tanpa network.
"""

import json
import math
import statistics
import sys
from pathlib import Path

VISIT_CAP = 25_000          # game di atas ini tidak eligible
BREAKOUT_LINE = 100_000     # target visits dalam 30 hari
PICK_LIMIT = 10

# Rezim minggu dari drift platform (kalibrasi data latih).
DRIFT_DEAD = 0.905          # di bawah ini: tidak ada breakout -> []
DRIFT_FLAT = 0.985          # di bawah ini: quiet; di atas ini: normal
DRIFT_HOT = 1.08            # di atas ini: viral

PICKS_QUIET = 2
PICKS_FLAT = 6
PICKS_HOT = 10

# Kalibrasi riwayat pendek dan spike.
SHRINK_DENOM = 2.0          # slope dikali n / (n + 2)
FRESH_PENALTY = 1.5         # penalti skor game berumur <= 2 hari
BURST_RATIO = 3.0           # lompatan harian di atas ini = spike
BURST_FLOOR = 100           # lompatan di bawah ini dianggap noise
OUTLIER_RATIO = 2.5         # winsorize nilai terbesar ke 2.5x runner-up

# Parameter tren dan proyeksi.
DECAY = 0.80                # bobot recency per hari
SLOPE_TOP = 0.35            # batas atas slope log harian
SLOPE_FLOOR = -0.10         # batas bawah slope log harian
TREND_TO_FUTURE = 0.62      # slope terukur -> laju proyeksi
DAILY_FADE = 0.96           # peluruhan laju per hari dalam proyeksi
DRIFT_WEIGHT = 0.14         # pengaruh drift platform pada laju


def bound(x, lo, hi):
    """Jepit x ke interval [lo, hi]."""
    return lo if x < lo else hi if x > hi else x


def as_int(value, default=0):
    """Coerce ke int; nilai yang bukan angka -> default.

    Snapshot grader selalu berisi integer, tapi satu field rusak
    (mis. string kosong) tidak boleh menggagalkan seluruh run —
    game yang bersangkutan cukup diperlakukan sebagai 0.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def history(game):
    """Deret daily_visits sejak rilis; nol pra-rilis dibuang.

    Deret dipotong ke days_since_release hari terakhir. Bila tidak ada
    data sama sekali, kembalikan [0] agar langkah berikut aman.
    """
    raw = game.get("daily_visits") or []
    age = max(1, as_int(game.get("days_since_release"), 1))
    series = [max(0, as_int(v)) for v in raw]
    if not series:
        return [0]
    keep = min(len(series), age)
    return series[len(series) - keep:]


def trim_burst(series):
    """Potong deret tepat sebelum lompatan harian > 3x.

    Spike satu hari lalu padam dalam hitungan hari, jadi data
    sesudahnya bukan baseline sejati game. Di data latih tidak satu
    pun breakout punya lompatan > 2.5x, sementara ratusan game
    non-breakout punya.
    """
    for i in range(1, len(series)):
        before = series[i - 1]
        if before > 0 and series[i] > BURST_RATIO * before \
                and series[i] >= BURST_FLOOR:
            return series[:i]
    return list(series)


def tame_peak(series):
    """Winsorize: cap nilai terbesar ke 2.5x nilai terbesar kedua.

    Hanya bila deret punya >= 3 titik dan nilai terbesarnya jauh di
    atas yang kedua — membuang sisa satu hari ekstrem yang lolos
    dari pemotongan spike (mis. spike di hari terakhir).
    """
    if len(series) < 3:
        return list(series)
    ordered = sorted(series, reverse=True)
    runner_up = max(1, ordered[1])
    if ordered[0] > OUTLIER_RATIO * runner_up:
        cap = OUTLIER_RATIO * ordered[1]
        return [v if v <= cap else cap for v in series]
    return list(series)


def recency_slope(series):
    """Slope log harian dari regresi linear berbobot recency.

    Bobot hari ke-i adalah 0.80^(n-1-i): hari terakhir paling
    berpengaruh. Hasil dijepit ke [-0.10, 0.35].
    """
    n = len(series)
    if n < 2:
        return 0.0
    weights = [DECAY ** (n - 1 - i) for i in range(n)]
    wsum = sum(weights)
    xs = range(n)
    ys = [math.log1p(v) for v in series]
    x_bar = sum(w * x for w, x in zip(weights, xs)) / wsum
    y_bar = sum(w * y for w, y in zip(weights, ys)) / wsum
    sxx = sum(w * (x - x_bar) ** 2 for w, x in zip(weights, xs))
    if sxx <= 1e-12:
        return 0.0
    sxy = sum(w * (x - x_bar) * (y - y_bar)
              for w, x, y in zip(weights, xs, ys))
    return bound(sxy / sxx, SLOPE_FLOOR, SLOPE_TOP)


def retention(game):
    """Staying power 0..1 dari favorites/visits + durasi sesi."""
    visits = max(0, as_int(game.get("visits")))
    favorites = max(0, as_int(game.get("favorites")))
    fav_rate = (favorites + 10.0) / (visits + 200.0)
    fav_part = fav_rate / (fav_rate + 0.035)
    minutes = max(0.0, float(game.get("avg_session_min", 0.0)))
    sess_part = minutes / (minutes + 9.0)
    return 0.55 * fav_part + 0.45 * sess_part


def market_drift(games):
    """Drift trafik platform dari game mapan (netral: tak eligible).

    Untuk tiap game mapan (visits >= 25.000, umur >= 14 hari, 14 hari
    data): rasio jumlah visits 7 hari terakhir vs 7 hari sebelumnya,
    plus rasio rata-rata 3 hari terakhir vs rata-rata 4 hari tengah.
    Drift = clamp(0.65*median7 + 0.35*median3, 0.40, 2.20); bila tidak
    ada game mapan yang memenuhi syarat, drift = 1.0.
    """
    week_ratios = []
    tail_ratios = []
    for g in games:
        if as_int(g.get("visits")) < VISIT_CAP:
            continue
        if as_int(g.get("days_since_release")) < 14:
            continue
        raw = g.get("daily_visits") or []
        if len(raw) < 14:
            continue
        window = [max(0, as_int(v)) for v in raw[-14:]]
        first_week = sum(window[:7])
        second_week = sum(window[7:])
        if first_week < 100:
            continue
        week_ratios.append(second_week / first_week)
        mid_days = sum(window[7:11]) / 4.0
        last_days = sum(window[11:]) / 3.0
        if mid_days >= 10.0:
            tail_ratios.append(last_days / mid_days)
    if not week_ratios:
        return 1.0
    med_week = statistics.median(week_ratios)
    med_tail = statistics.median(tail_ratios) if tail_ratios else med_week
    return bound(0.65 * med_week + 0.35 * med_tail, 0.40, 2.20)


def project(level, growth):
    """Akumulasi visits 30 hari dari level harian + laju teredam.

    Tiap hari laju kumulatif bertambah `growth` lalu `growth` dikali
    0.96; level hari itu = level * exp(clamp(kumulatif, -3, 3)).
    """
    if level <= 0:
        return 0.0
    total = 0.0
    cum = 0.0
    step = growth
    for _ in range(30):
        cum += step
        step *= DAILY_FADE
        total += level * math.exp(bound(cum, -3.0, 3.0))
    return total


def score_game(game, drift):
    """Skor ranking satu game eligible; makin besar makin yakin breakout."""
    visits = max(0, as_int(game.get("visits")))
    series = tame_peak(trim_burst(history(game)))
    n = len(series)
    # Shrinkage: slope dari riwayat pendek jauh lebih berisik, jadi
    # ditarik ke nol sebanding dengan pendeknya riwayat.
    slope = recency_slope(series) * n / (n + SHRINK_DENOM)
    stay = retention(game)
    recent = sum(series[-3:]) / min(3, n)

    if n <= 2:
        # Riwayat 1-2 hari: slope tak bermakna; andalkan level + staying,
        # dengan penalti karena game semuda ini hampir tak terprediksi.
        base = math.log(max(1e-6, recent * 30.0
                            / max(1, BREAKOUT_LINE - visits)))
        rising = 0.6 if n == 2 and series[-1] >= series[-2] else 0.0
        return base + 2.2 * (stay - 0.5) + rising - FRESH_PENALTY

    # Momentum: level 3 hari terakhir vs 3 hari pertama deret bersih.
    early = sum(series[:3]) / min(3, n)
    momentum = bound(math.log((recent + 5.0) / (early + 5.0)), -0.8, 1.2)

    growth = bound(
        TREND_TO_FUTURE * slope
        + DRIFT_WEIGHT * (drift - 1.0)
        + 0.05 * (stay - 0.5)
        + 0.03 * momentum,
        -0.12, 0.22,
    )
    projected = project(recent, growth)
    needed = max(1, BREAKOUT_LINE - visits)
    reach = projected / needed

    # Penalti fade: puncak bukan di hari terakhir dan ekor jauh di bawah
    # puncak -> game sedang padam setelah launch, bukan tumbuh.
    fade = 1.0
    if n >= 4:
        peak = max(series)
        peak_pos = max(range(n), key=lambda i: series[i])
        if peak > 0 and peak_pos < n - 1:
            tail = sum(series[-2:]) / 2.0
            fade_ratio = tail / peak
            if fade_ratio < 0.45:
                fade = bound(fade_ratio / 0.45, 0.15, 1.0)
    return (math.log(max(1e-6, reach)) + 0.5 * (stay - 0.5)
            + 0.3 * math.log(max(0.15, fade)))


def select(snapshot):
    """Peringkat id game eligible; list kosong di minggu tanpa breakout."""
    games = snapshot.get("games") or []
    drift = market_drift(games)

    # Minggu tanpa breakout: list kosong — jangan ambil risiko.
    if drift < DRIFT_DEAD:
        return []

    scored = []
    seen = set()
    for g in games:
        gid = str(g.get("id", ""))
        visits = as_int(g.get("visits"))
        if not gid or gid in seen or visits >= VISIT_CAP:
            continue
        seen.add(gid)
        scored.append((score_game(g, drift), gid))
    # Urutan deterministik: skor turun, lalu id naik sebagai tie-breaker.
    scored.sort(key=lambda item: (-item[0], item[1]))

    if drift >= DRIFT_HOT:
        limit = PICKS_HOT
    elif drift >= DRIFT_FLAT:
        limit = PICKS_FLAT
    else:
        limit = PICKS_QUIET
    return [gid for _, gid in scored[:limit]]


def emit(in_path, out_path):
    """Baca satu snapshot, tulis jawaban JSON-nya."""
    snapshot = json.loads(Path(in_path).read_text(encoding="utf-8"))
    ranked = select(snapshot)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(
        json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def run():
    # Argumen eksplisit (untuk tes lokal): main.py <input> [output].
    # Bila path yang disebut tidak ada, laporkan kesalahan dan berhenti —
    # jangan diam-diam beralih ke /input, supaya tes lokal yang salah
    # ketik tidak malah memproses snapshot lain tanpa disadari.
    if len(sys.argv) >= 2:
        arg = Path(sys.argv[1])
        if arg.is_file():
            if len(sys.argv) >= 3:
                emit(arg, sys.argv[2])
            else:
                snapshot = json.loads(arg.read_text(encoding="utf-8"))
                sys.stdout.write(
                    json.dumps({"ranked": select(snapshot)},
                               separators=(",", ":")) + "\n")
            return
        sys.stderr.write(f"input tidak ditemukan: {arg}\n")
        raise SystemExit(2)

    input_dir = Path("/input")
    output_dir = Path("/output")
    if input_dir.is_dir():
        in_files = sorted(input_dir.glob("*.in"))
        if in_files:
            for in_path in in_files:
                emit(in_path, output_dir / (in_path.stem + ".out"))
            return

    # Fallback stdin -> stdout hanya bila /input tidak ada (atau kosong).
    raw = sys.stdin.read().strip()
    if raw:
        snapshot = json.loads(raw)
        ranked = select(snapshot)
    else:
        ranked = []
    sys.stdout.write(
        json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run()
