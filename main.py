#!/usr/bin/env python3
"""Undervisited Radar: prediksi game Roblox yang akan breakout.

Membaca satu snapshot JSON dan menulis daftar peringkat maksimal 10 id game
(visits < 25.000) yang diperkirakan menembus 100.000 visits dalam 30 hari
berikutnya.

Kontrak I/O: baca /input/<id>.in, tulis /output/<id>.out. Bila direktori
/input tidak ada, baca stdin dan tulis stdout sebagai fallback.

Metode (dikalibrasi dari 12 snapshot latih di kit):
  * Drift platform diukur dari game mapan (visits >= 25.000): median rasio
    trafik 7 hari terakhir vs 7 hari sebelumnya. Drift memisahkan jenis
    minggu dengan bersih di data latih: tanpa-breakout < 0.89, quiet
    0.92-0.97, normal 0.99-1.02, viral 1.16-1.18.
  * Spike satu hari dipotong: lompatan harian > 3x dari hari sebelumnya
    adalah ciri spike yang padam (0 dari 57 breakout di data latih punya
    lompatan > 2.5x). Deret dipotong tepat sebelum lompatan agar slope dan
    level dihitung dari baseline sejati.
  * Skor per game: slope log-linear berbobot-recency pada deret bersih,
    level 3 hari terakhir, dan staying power (favorites/visits +
    avg_session_min). Proyeksi 30 hari dengan compounding teredam
    dibandingkan dengan kebutuhan visits menuju 100.000.
  * Game berumur pendek (riwayat 1-4 hari) adalah lotre: slope dari 3-4
    titik sangat berisik dan game n<=2 hampir tidak terprediksi (9 dari
    ~130 game n<=2 di data latih breakout, tanpa pemisah jelas dari
    favorites/session). Karena itu slope di-shrink berdasarkan panjang
    riwayat (faktor n/(n+2)) dan game n<=2 kena penalti skor -1.5, supaya
    mereka hanya mengisi slot bawah di minggu viral, bukan peringkat atas.
  * Jumlah pick mengikuti rezim minggu: quiet 2, normal 6, viral 10;
    minggu tanpa breakout -> list kosong. Di minggu quiet, pick ke-3
    hampir selalu salah di data latih (p01/p02 turun 0.61 -> 0.47).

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
SHRINK_K = 2.0             # slope *= n / (n + SHRINK_K)
NEW_GAME_PENALTY = 1.5     # penalti skor untuk game riwayat <= 2 hari

# Parameter skoring.
RECENCY_DECAY = 0.80        # bobot eksponensial hari terakhir
SLOPE_CLAMP = 0.35          # batas slope log harian
GROWTH_SCALE = 0.62         # slope terukur -> laju masa depan (teredam)
GROWTH_DAMP = 0.96          # peluruhan laju per hari dalam proyeksi
DRIFT_BETA = 0.14           # pengaruh drift platform pada laju
SPIKE_JUMP = 3.0            # rasio lompatan harian = spike
SPIKE_MIN_VALUE = 100       # lompatan di bawah ini diabaikan (noise kecil)


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def active_days(game):
    """Deret daily_visits sejak game rilis (buang nol pra-rilis)."""
    raw = game.get("daily_visits") or []
    days = max(1, int(game.get("days_since_release", 1)))
    series = [max(0, int(v)) for v in raw]
    if not series:
        return [0]
    return series[-min(len(series), days):]


def despike(series):
    """Potong deret tepat sebelum lompatan harian > 3x (spike satu hari).

    Data pasca-spike terkontaminasi (spike lalu padam dalam hitungan hari);
    baseline pra-spike adalah level sejati game. Di data latih, tidak satu
    pun breakout yang punya lompatan > 2.5x, sementara ratusan game
    non-breakout memilikinya.
    """
    for i in range(1, len(series)):
        prev = series[i - 1]
        if prev > 0 and series[i] > SPIKE_JUMP * prev and series[i] >= SPIKE_MIN_VALUE:
            return series[:i]
    return list(series)


def winsorize(series):
    """Cap nilai terbesar ke 2.5x nilai terbesar kedua bila jauh lebih besar.

    Menghilangkan sisa pengaruh satu hari ekstrem yang lolos dari despike
    (mis. spike di hari terakhir tanpa hari pembanding sesudahnya).
    """
    if len(series) < 3:
        return list(series)
    ordered = sorted(series, reverse=True)
    if ordered[0] > 2.5 * max(1, ordered[1]):
        cap = 2.5 * ordered[1]
        return [min(v, cap) for v in series]
    return list(series)


def log_slope(series):
    """Regresi linear berbobot-recency pada log1p deret; laju harian."""
    n = len(series)
    if n < 2:
        return 0.0
    weights = [RECENCY_DECAY ** (n - 1 - i) for i in range(n)]
    total_w = sum(weights)
    xs = list(range(n))
    ys = [math.log1p(v) for v in series]
    x_bar = sum(w * x for w, x in zip(weights, xs)) / total_w
    y_bar = sum(w * y for w, y in zip(weights, ys)) / total_w
    denom = sum(w * (x - x_bar) ** 2 for w, x in zip(weights, xs))
    if denom <= 1e-12:
        return 0.0
    num = sum(w * (x - x_bar) * (y - y_bar)
              for w, x, y in zip(weights, xs, ys))
    return clamp(num / denom, -0.10, SLOPE_CLAMP)


def stay_factor(game):
    """Staying power 0..1 dari rasio favorites/visits + durasi sesi."""
    visits = max(0, int(game.get("visits", 0)))
    favorites = max(0, int(game.get("favorites", 0)))
    fav_rate = (favorites + 10.0) / (visits + 200.0)
    fav_norm = fav_rate / (fav_rate + 0.035)
    sess = max(0.0, float(game.get("avg_session_min", 0.0)))
    sess_norm = sess / (sess + 9.0)
    return 0.55 * fav_norm + 0.45 * sess_norm


def platform_drift(games):
    """Drift trafik platform dari game mapan (tidak eligible, jadi netral)."""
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
        d = [max(0, int(v)) for v in raw[-14:]]
        first7, last7 = sum(d[:7]), sum(d[7:])
        if first7 < 100:
            continue
        ratios_7d.append(last7 / first7)
        mid4 = sum(d[7:11]) / 4.0
        last3 = sum(d[11:]) / 3.0
        if mid4 >= 10.0:
            ratios_3d.append(last3 / mid4)
    if not ratios_7d:
        return 1.0
    med_7d = statistics.median(ratios_7d)
    med_3d = statistics.median(ratios_3d) if ratios_3d else med_7d
    return clamp(0.65 * med_7d + 0.35 * med_3d, 0.40, 2.20)


def project_30d(level, growth):
    """Akumulasi visits 30 hari dari level harian + laju teredam."""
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


def score_game(game, drift):
    """Skor ranking satu game eligible; makin besar makin yakin breakout."""
    visits = max(0, int(game.get("visits", 0)))
    series = winsorize(despike(active_days(game)))
    n = len(series)
    # Shrinkage: slope dari riwayat pendek jauh lebih berisik, jadi
    # ditarik ke nol sebanding dengan pendeknya riwayat.
    slope = log_slope(series) * n / (n + SHRINK_K)
    stay = stay_factor(game)
    last3 = sum(series[-3:]) / min(3, n)

    if n <= 2:
        # Riwayat 1-2 hari: slope tak bermakna; andalkan level + staying,
        # dengan penalti karena game semuda ini hampir tak terprediksi.
        base = math.log(max(1e-6, last3 * 30.0 / max(1, TARGET_VISITS - visits)))
        bonus = 0.6 if n == 2 and series[-1] >= series[-2] else 0.0
        return base + 2.2 * (stay - 0.5) + bonus - NEW_GAME_PENALTY

    # Momentum: level 3 hari terakhir vs 3 hari pertama deret bersih.
    # Mengukur pertumbuhan sepanjang jendela, bukan hanya sepertiga akhir.
    first3 = sum(series[:3]) / min(3, n)
    momentum = clamp(math.log((last3 + 5.0) / (first3 + 5.0)), -0.8, 1.2)

    growth = clamp(
        GROWTH_SCALE * slope
        + DRIFT_BETA * (drift - 1.0)
        + 0.05 * (stay - 0.5)
        + 0.03 * momentum,
        -0.12, 0.22,
    )
    projected = project_30d(last3, growth)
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


def predict(snapshot):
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
        scored.append((score_game(g, drift), gid))
    # Urutan deterministik: skor turun, lalu id naik sebagai tie-breaker.
    scored.sort(key=lambda t: (-t[0], t[1]))

    if drift >= DRIFT_VIRAL:
        k = PICKS_VIRAL
    elif drift >= DRIFT_NORMAL:
        k = PICKS_NORMAL
    else:
        k = PICKS_QUIET
    return [gid for _, gid in scored[:k]]


def run_file(in_path, out_path):
    snapshot = json.loads(Path(in_path).read_text(encoding="utf-8"))
    ranked = predict(snapshot)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(
        json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def main():
    # Argumen eksplisit (untuk tes lokal): main.py <input> [output].
    if len(sys.argv) >= 2:
        arg = Path(sys.argv[1])
        if arg.is_file():
            if len(sys.argv) >= 3:
                run_file(arg, sys.argv[2])
            else:
                snapshot = json.loads(arg.read_text(encoding="utf-8"))
                sys.stdout.write(
                    json.dumps({"ranked": predict(snapshot)},
                               separators=(",", ":")) + "\n")
            return

    input_dir = Path("/input")
    output_dir = Path("/output")
    if input_dir.is_dir():
        in_files = sorted(input_dir.glob("*.in"))
        if in_files:
            for in_path in in_files:
                run_file(in_path, output_dir / (in_path.stem + ".out"))
            return

    # Fallback stdin -> stdout hanya bila /input tidak ada (atau kosong).
    raw = sys.stdin.read().strip()
    if raw:
        snapshot = json.loads(raw)
        ranked = predict(snapshot)
    else:
        ranked = []
    sys.stdout.write(
        json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
