#!/usr/bin/env python3
"""Radar Undervisited: peringkat game Roblox yang diprediksi breakout.

Program membaca satu snapshot JSON berisi catatan game Roblox lalu menulis
peringkat maksimal 10 id game (visits di bawah 25.000) yang paling mungkin
menembus 100.000 visits dalam 30 hari ke depan.

Cara pakai (grader): program membaca /input/<id>.in dan menulis
/output/<id>.out. Kalau direktori /input tidak ada, program membaca stdin
dan menulis stdout. Untuk tes lokal bisa juga dipanggil sebagai
``main.py <input> [output]``.

Gagasan intinya, dikalibrasi dari 12 snapshot latih di kit:
  * Arah angin platform diukur dari game mapan (visits >= 25.000):
    median rasio trafik 7 hari terakhir terhadap 7 hari sebelumnya,
    dicampur rasio 3 hari terakhir terhadap 4 hari tengahnya. Drift ini
    membedakan minggu tanpa breakout, minggu quiet, normal, dan viral,
    dan jumlah pick mengikuti rezimnya (0, 2, 6, atau 10).
  * Deret harian tiap game dibersihkan dulu: lonjakan satu hari yang
    padam dipotong, nilai ekstrem tunggal di-winsorize, lalu slope
    log-linear berbobot-recency dihitung dan di-shrink menurut panjang
    riwayat — riwayat 1-2 hari terlalu berisik untuk dipercaya penuh.
  * Skor tiap game membandingkan proyeksi 30 hari (level terakhir yang
    dikompound dengan laju teredam) dengan sisa visits menuju 100.000,
    dikoreksi staying power (rasio favorites dan durasi sesi) serta
    penalti fade untuk game yang puncaknya sudah lewat.

Python 3.13, standard library saja, deterministik, tanpa network.
"""

import json
import math
import statistics
import sys
from pathlib import Path

MAX_VISITS = 25_000
TARGET_VISITS = 100_000
MAX_PICKS = 10

# Ambang drift platform (kalibrasi data latih).
DRIFT_NO_BREAKOUT = 0.905   # di bawah ini: minggu tanpa breakout -> []
DRIFT_NORMAL = 0.985        # di bawah ini: quiet; di atas ini: normal
DRIFT_VIRAL = 1.08          # di atas ini: viral

# Jumlah pick per rezim minggu.
PICKS_QUIET = 2
PICKS_NORMAL = 6
PICKS_VIRAL = 10

# Kalibrasi riwayat pendek.
SHRINK_K = 2.0              # slope *= n / (n + SHRINK_K)
NEW_GAME_PENALTY = 1.5      # penalti skor untuk game riwayat <= 2 hari

# Parameter skoring.
RECENCY_DECAY = 0.80        # bobot eksponensial hari terakhir
SLOPE_CLAMP = 0.35          # batas slope log harian
GROWTH_SCALE = 0.62         # slope terukur -> laju masa depan (teredam)
GROWTH_DAMP = 0.96          # peluruhan laju per hari dalam proyeksi
DRIFT_BETA = 0.14           # pengaruh drift platform pada laju
SPIKE_JUMP = 3.0            # rasio lompatan harian = spike
SPIKE_MIN_VALUE = 100       # lompatan di bawah ini diabaikan (noise kecil)


def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def recent_series(game):
    """Deret daily_visits sejak game rilis (nol pra-rilis dibuang).

    Deret dipotong ke days_since_release hari terakhir; bila kosong,
    kembalikan [0] supaya langkah berikut selalu punya deret.
    """
    raw = game.get("daily_visits") or []
    age = max(1, int(game.get("days_since_release", 1)))
    cleaned = [max(0, int(v)) for v in raw]
    if not cleaned:
        return [0]
    return cleaned[-min(len(cleaned), age):]


def cut_spike(series):
    """Potong deret tepat sebelum lompatan harian > 3x (spike satu hari).

    Spike lalu padam dalam hitungan hari, jadi data pasca-spike bukan
    baseline sejati game. Di data latih tidak satu pun breakout yang
    punya lompatan > 2.5x, sementara ratusan game non-breakout punya.
    """
    for i in range(1, len(series)):
        prev = series[i - 1]
        if prev > 0 and series[i] > SPIKE_JUMP * prev and series[i] >= SPIKE_MIN_VALUE:
            return series[:i]
    return list(series)


def cap_outlier(series):
    """Winsorize: cap nilai terbesar ke 2.5x nilai terbesar kedua.

    Hanya bila deret punya >= 3 titik dan nilai terbesarnya jauh di atas
    yang kedua — menghilangkan sisa satu hari ekstrem yang lolos dari
    pemotongan spike (mis. spike di hari terakhir).
    """
    if len(series) < 3:
        return list(series)
    ranked = sorted(series, reverse=True)
    if ranked[0] > 2.5 * max(1, ranked[1]):
        limit = 2.5 * ranked[1]
        return [min(v, limit) for v in series]
    return list(series)


def weighted_log_slope(series):
    """Regresi linear berbobot-recency pada log1p deret; laju harian.

    Bobot hari ke-i adalah 0.80^(n-1-i) sehingga hari terakhir paling
    berpengaruh. Hasil di-clamp ke [-0.10, 0.35].
    """
    n = len(series)
    if n < 2:
        return 0.0
    weights = [RECENCY_DECAY ** (n - 1 - i) for i in range(n)]
    total = sum(weights)
    xs = list(range(n))
    ys = [math.log1p(v) for v in series]
    x_mean = sum(w * x for w, x in zip(weights, xs)) / total
    y_mean = sum(w * y for w, y in zip(weights, ys)) / total
    denom = sum(w * (x - x_mean) ** 2 for w, x in zip(weights, xs))
    if denom <= 1e-12:
        return 0.0
    numer = sum(w * (x - x_mean) * (y - y_mean)
                for w, x, y in zip(weights, xs, ys))
    return clamp(numer / denom, -0.10, SLOPE_CLAMP)


def staying_power(game):
    """Staying power 0..1 dari rasio favorites/visits + durasi sesi."""
    visits = max(0, int(game.get("visits", 0)))
    favorites = max(0, int(game.get("favorites", 0)))
    fav_rate = (favorites + 10.0) / (visits + 200.0)
    fav_norm = fav_rate / (fav_rate + 0.035)
    session = max(0.0, float(game.get("avg_session_min", 0.0)))
    sess_norm = session / (session + 9.0)
    return 0.55 * fav_norm + 0.45 * sess_norm


def platform_drift(games):
    """Drift trafik platform dari game mapan (tidak eligible, jadi netral).

    Untuk tiap game mapan (visits >= 25.000, umur >= 14 hari, 14 hari
    data): rasio jumlah visits 7 hari terakhir vs 7 hari sebelumnya,
    plus rasio rata-rata 3 hari terakhir vs rata-rata 4 hari tengah.
    Drift = clamp(0.65*median7 + 0.35*median3, 0.40, 2.20); bila tidak
    ada game mapan, drift = 1.0.
    """
    ratios_7d = []
    ratios_3d = []
    for g in games:
        if int(g.get("visits", 0)) < MAX_VISITS:
            continue
        if int(g.get("days_since_release", 0)) < 14:
            continue
        raw = g.get("daily_visits") or []
        if len(raw) < 14:
            continue
        window = [max(0, int(v)) for v in raw[-14:]]
        first7 = sum(window[:7])
        last7 = sum(window[7:])
        if first7 < 100:
            continue
        ratios_7d.append(last7 / first7)
        mid4 = sum(window[7:11]) / 4.0
        last3 = sum(window[11:]) / 3.0
        if mid4 >= 10.0:
            ratios_3d.append(last3 / mid4)
    if not ratios_7d:
        return 1.0
    med_7d = statistics.median(ratios_7d)
    med_3d = statistics.median(ratios_3d) if ratios_3d else med_7d
    return clamp(0.65 * med_7d + 0.35 * med_3d, 0.40, 2.20)


def forecast_30d(level, growth):
    """Akumulasi visits 30 hari dari level harian + laju teredam.

    Tiap hari laju kumulatif bertambah `growth` lalu `growth` dikali
    0.96; level hari itu = level * exp(clamp(cum, -3, 3)).
    """
    if level <= 0:
        return 0.0
    total = 0.0
    cum = 0.0
    step = growth
    for _ in range(30):
        cum += step
        step *= GROWTH_DAMP
        total += level * math.exp(clamp(cum, -3.0, 3.0))
    return total


def rank_score(game, drift):
    """Skor ranking satu game eligible; makin besar makin yakin breakout."""
    visits = max(0, int(game.get("visits", 0)))
    series = cap_outlier(cut_spike(recent_series(game)))
    n = len(series)
    # Shrinkage: slope dari riwayat pendek jauh lebih berisik, jadi
    # ditarik ke nol sebanding dengan pendeknya riwayat.
    slope = weighted_log_slope(series) * n / (n + SHRINK_K)
    stay = staying_power(game)
    last3 = sum(series[-3:]) / min(3, n)

    if n <= 2:
        # Riwayat 1-2 hari: slope tak bermakna; andalkan level + staying,
        # dengan penalti karena game semuda ini hampir tak terprediksi.
        base = math.log(max(1e-6, last3 * 30.0 / max(1, TARGET_VISITS - visits)))
        bonus = 0.6 if n == 2 and series[-1] >= series[-2] else 0.0
        return base + 2.2 * (stay - 0.5) + bonus - NEW_GAME_PENALTY

    # Momentum: level 3 hari terakhir vs 3 hari pertama deret bersih.
    first3 = sum(series[:3]) / min(3, n)
    momentum = clamp(math.log((last3 + 5.0) / (first3 + 5.0)), -0.8, 1.2)

    growth = clamp(
        GROWTH_SCALE * slope
        + DRIFT_BETA * (drift - 1.0)
        + 0.05 * (stay - 0.5)
        + 0.03 * momentum,
        -0.12, 0.22,
    )
    projected = forecast_30d(last3, growth)
    needed = max(1, TARGET_VISITS - visits)
    reach = projected / needed

    # Penalti fade: puncak bukan di hari terakhir dan ekor jauh di bawah
    # puncak -> game sedang padam setelah launch, bukan tumbuh.
    fade_mult = 1.0
    if n >= 4:
        peak = max(series)
        peak_idx = max(range(n), key=lambda i: series[i])
        if peak > 0 and peak_idx < n - 1:
            tail = sum(series[-2:]) / 2.0
            fade_ratio = tail / peak
            if fade_ratio < 0.45:
                fade_mult = clamp(fade_ratio / 0.45, 0.15, 1.0)
    return (math.log(max(1e-6, reach)) + 0.5 * (stay - 0.5)
            + 0.3 * math.log(max(0.15, fade_mult)))


def rank_games(snapshot):
    """Peringkat id game eligible; list kosong di minggu tanpa breakout."""
    games = snapshot.get("games") or []
    drift = platform_drift(games)

    # Minggu tanpa breakout: list kosong (skor 1) — jangan ambil risiko.
    if drift < DRIFT_NO_BREAKOUT:
        return []

    scored = []
    seen = set()
    for g in games:
        gid = str(g.get("id", ""))
        visits = int(g.get("visits", 0))
        if not gid or gid in seen or visits >= MAX_VISITS:
            continue
        seen.add(gid)
        scored.append((rank_score(g, drift), gid))
    # Urutan deterministik: skor turun, lalu id naik sebagai tie-breaker.
    scored.sort(key=lambda item: (-item[0], item[1]))

    if drift >= DRIFT_VIRAL:
        limit = PICKS_VIRAL
    elif drift >= DRIFT_NORMAL:
        limit = PICKS_NORMAL
    else:
        limit = PICKS_QUIET
    return [gid for _, gid in scored[:limit]]


def write_answer(in_path, out_path):
    snapshot = json.loads(Path(in_path).read_text(encoding="utf-8"))
    ranked = rank_games(snapshot)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(
        json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def main():
    # Argumen eksplisit (untuk tes lokal): main.py <input> [output].
    # Bila path yang disebut tidak ada, laporkan kesalahan dan berhenti —
    # jangan diam-diam beralih ke /input, supaya tes lokal yang salah
    # ketik tidak malah memproses snapshot lain tanpa disadari.
    if len(sys.argv) >= 2:
        arg = Path(sys.argv[1])
        if arg.is_file():
            if len(sys.argv) >= 3:
                write_answer(arg, sys.argv[2])
            else:
                snapshot = json.loads(arg.read_text(encoding="utf-8"))
                sys.stdout.write(
                    json.dumps({"ranked": rank_games(snapshot)},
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
                write_answer(in_path, output_dir / (in_path.stem + ".out"))
            return

    # Fallback stdin -> stdout hanya bila /input tidak ada (atau kosong).
    raw = sys.stdin.read().strip()
    if raw:
        snapshot = json.loads(raw)
        ranked = rank_games(snapshot)
    else:
        ranked = []
    sys.stdout.write(
        json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
